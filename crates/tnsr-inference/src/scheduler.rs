//! CPU scheduling reference for a bounded paged KV pool. Each slot denotes
//! one backend page at one logical depth. This module plans ownership and
//! work ranges. It neither runs kernels nor manages device synchronization.
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, VecDeque},
    ops::Range,
    sync::{Arc, Weak},
};

/// IDs must uniquely identify the exact settings within this scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scope {
    pub revision: u64,
    pub adapter: u64,
    pub tokenizer_template: u64,
    pub attention: u64,
    pub precision: u64,
    pub isolation: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub logical_depths: usize,
    pub tokens_per_page: usize,
    pub physical_pages: usize,
    pub max_context: usize,
    pub max_requests: usize,
    /// Across all prompt chunks in one turn, in addition to one position
    /// per ready decoder. Pending requests retain their place in the queue.
    pub prefill_budget: usize,
    pub chunk_size: usize,
}

struct Prefix {
    scope: Scope,
    prompt: Arc<[u32]>,
    pages: Vec<Arc<usize>>,
}

struct Request {
    prefix: Prefix,
    position: usize,
    end: usize,
    reserved: usize,
    pending: Option<Arc<()>>,
    cancelled: bool,
}

/// Complete a job only after every backend access to its pages has finished.
#[derive(Debug)]
#[must_use]
pub struct Job {
    ticket: Arc<()>,
    id: u64,
    scope: Scope,
    range: Range<usize>,
    decode: bool,
    pages: Vec<usize>,
}

impl Job {
    pub fn id(&self) -> u64 {
        self.id
    }
    /// Route draining jobs to the original model and adapter after reload.
    pub fn scope(&self) -> Scope {
        self.scope
    }
    pub fn positions(&self) -> Range<usize> {
        self.range.clone()
    }
    pub fn is_decode(&self) -> bool {
        self.decode
    }
    /// Token pages in order, with one slot per logical depth within each page.
    pub fn pages(&self) -> &[usize] {
        &self.pages
    }
}

/// Ready queues and in-flight work share one request bound. Admission
/// reserves enough slots to finish. Physical pages are assigned on demand.
pub struct Scheduler {
    limits: Limits,
    revision: u64,
    slots: Vec<Weak<usize>>,
    prefixes: VecDeque<Prefix>,
    requests: BTreeMap<u64, Request>,
    prompts: VecDeque<u64>,
    decoders: VecDeque<u64>,
}

impl Scheduler {
    pub fn new(limits: Limits, revision: u64) -> Result<Self> {
        ensure!(
            limits.logical_depths > 0
                && limits.tokens_per_page > 0
                && limits.physical_pages >= limits.logical_depths
                && limits.max_context > 0
                && limits.max_requests > 0
                && limits.prefill_budget > 0
                && limits.chunk_size > 0,
            "invalid scheduler limits"
        );
        let mut slots = Vec::new();
        slots.try_reserve_exact(limits.physical_pages)?;
        slots.resize_with(limits.physical_pages, Weak::new);
        Ok(Self {
            limits,
            revision,
            slots,
            prefixes: VecDeque::new(),
            requests: BTreeMap::new(),
            prompts: VecDeque::new(),
            decoders: VecDeque::new(),
        })
    }

    pub fn live_pages(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.strong_count() > 0)
            .count()
    }

    /// Drain accepted work using the original weights. The caller retains
    /// those weights until all old requests have left the scheduler.
    pub fn reload(&mut self, revision: u64) -> Result<()> {
        ensure!(revision > self.revision, "model revisions must advance");
        self.revision = revision;
        self.prefixes.clear();
        Ok(())
    }

    /// Returns the number of skipped prompt positions. An aligned exact hit
    /// replays its final page for logits. Partial pages remain private.
    pub fn submit(
        &mut self,
        id: u64,
        scope: Scope,
        prompt: &[u32],
        decode_positions: usize,
    ) -> Result<usize> {
        let l = self.limits;
        ensure!(scope.revision == self.revision, "stale model revision");
        ensure!(
            !self.requests.contains_key(&id) && self.requests.len() < l.max_requests,
            "duplicate request or queue full"
        );
        let end = prompt
            .len()
            .checked_add(decode_positions)
            .context("request length overflow")?;
        ensure!(
            !prompt.is_empty() && end <= l.max_context,
            "invalid prompt or context overflow"
        );
        let required = end
            .div_ceil(l.tokens_per_page)
            .checked_mul(l.logical_depths)
            .context("page count overflow")?;
        ensure!(required <= l.physical_pages, "request exceeds KV pool");

        let mut pages = Vec::new();
        for cached in self.prefixes.iter().filter(|p| p.scope == scope) {
            let common = prompt[..prompt.len() - 1]
                .iter()
                .zip(cached.prompt.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let count = common / l.tokens_per_page * l.logical_depths;
            if count > pages.len() {
                pages = cached.pages[..count].to_vec();
            }
        }
        let position = pages.len() / l.logical_depths * l.tokens_per_page;
        let reserved = required - pages.len();
        let outstanding: usize = self.requests.values().map(|r| r.reserved).sum();
        let needed = outstanding
            .checked_add(reserved)
            .context("reservation overflow")?;
        while l.physical_pages - self.live_pages() < needed {
            // Active and in-flight references keep their slots even when
            // the associated cached prefix is evicted.
            self.prefixes
                .pop_front()
                .context("insufficient free KV pages")?;
        }
        let prefix = Prefix {
            scope,
            prompt: prompt.into(),
            pages,
        };
        self.requests.insert(
            id,
            Request {
                prefix,
                position,
                end,
                reserved,
                pending: None,
                cancelled: false,
            },
        );
        self.prompts.push_back(id);
        Ok(position)
    }

    fn dispatch(&mut self, id: u64, count: usize, decode: bool) -> Result<Job> {
        let request = self
            .requests
            .get_mut(&id)
            .context("missing ready request")?;
        let start = request.position;
        let end = if decode {
            start + 1
        } else {
            start.saturating_add(count).min(request.prefix.prompt.len())
        };
        let needed = end.div_ceil(self.limits.tokens_per_page) * self.limits.logical_depths;
        let pages = &mut request.prefix.pages;
        let mut free = self
            .slots
            .iter_mut()
            .enumerate()
            .filter(|(_, s)| s.strong_count() == 0);
        while pages.len() < needed {
            let (index, slot) = free.next().context("missing reserved slot")?;
            let page = Arc::new(index);
            *slot = Arc::downgrade(&page);
            pages.push(page);
            request.reserved -= 1;
        }
        let ticket = Arc::new(());
        request.pending = Some(Arc::clone(&ticket));
        Ok(Job {
            id,
            scope: request.prefix.scope,
            range: start..end,
            decode,
            ticket,
            pages: pages.iter().map(|p| **p).collect(),
        })
    }

    /// Give all ready decodes one turn, then service prompt chunks in FIFO
    /// order. Completion requeues a partially processed prompt at the tail.
    pub fn turn(&mut self) -> Result<Vec<Job>> {
        let mut jobs = Vec::new();
        while let Some(id) = self.decoders.pop_front() {
            jobs.push(self.dispatch(id, 1, true)?);
        }
        let mut budget = self.limits.prefill_budget;
        while budget > 0 {
            let Some(id) = self.prompts.pop_front() else {
                break;
            };
            let job = self.dispatch(id, budget.min(self.limits.chunk_size), false)?;
            budget -= job.range.len();
            jobs.push(job);
        }
        Ok(jobs)
    }

    /// A cancelled job retains its pages until the caller acknowledges its
    /// backend fence via [Self::complete]. Queued work releases immediately.
    pub fn cancel(&mut self, id: u64) -> Result<()> {
        let request = self.requests.get_mut(&id).context("unknown request")?;
        if request.pending.is_some() {
            request.cancelled = true;
            request.reserved = 0;
        } else {
            self.requests.remove(&id);
            self.prompts.retain(|&r| r != id);
            self.decoders.retain(|&r| r != id);
        }
        Ok(())
    }

    /// Acknowledge completed reads and writes. Set `stop` after an early
    /// end token. For failed writes, cancel before acknowledging the fence.
    pub fn complete(&mut self, job: &Job, stop: bool) -> Result<()> {
        let id = job.id;
        let r = self.requests.get_mut(&id).context("unknown request")?;
        ensure!(
            r.pending
                .as_ref()
                .is_some_and(|p| Arc::ptr_eq(p, &job.ticket)),
            "stale completion"
        );
        r.pending = None;
        r.position = job.range.end;
        let prefix = &r.prefix;
        if !r.cancelled
            && prefix.scope.revision == self.revision
            && r.position == prefix.prompt.len()
        {
            let full = r.position / self.limits.tokens_per_page * self.limits.logical_depths;
            let tokens = full / self.limits.logical_depths * self.limits.tokens_per_page;
            let key = &prefix.prompt[..tokens];
            // Do not accumulate an entry per response sharing the same full pages.
            if full > 0
                && !self
                    .prefixes
                    .iter()
                    .any(|p| p.scope == prefix.scope && p.prompt.starts_with(key))
            {
                self.prefixes
                    .retain(|p| p.scope != prefix.scope || !key.starts_with(&p.prompt));
                self.prefixes.push_back(Prefix {
                    scope: prefix.scope,
                    prompt: key.into(),
                    pages: prefix.pages[..full].to_vec(),
                });
            }
        }
        if r.cancelled || stop || r.position == r.end {
            self.requests.remove(&id);
        } else if r.position < prefix.prompt.len() {
            self.prompts.push_back(id);
        } else {
            self.decoders.push_back(id);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
