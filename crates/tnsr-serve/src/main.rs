use anyhow::{Result, ensure};
use clap::Parser;
use std::{net::SocketAddr, path::PathBuf};

#[derive(Parser)]
#[command(about = "Serve one local model with OpenAI Chat Completions")]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long, default_value = "local")]
    id: String,
    #[arg(long, default_value = "127.0.0.1:8080")]
    listen: SocketAddr,
    #[arg(long, default_value_t = 4)]
    queue: usize,
    #[command(flatten)]
    session: tnsr_hf::SessionArgs,
}

struct Local(tnsr_hf::Model);
impl tnsr_serve::Model for Local {
    fn supports_tools(&self) -> bool {
        self.0.supports_tools()
    }
    fn vocabulary(&self) -> usize {
        self.0.vocabulary()
    }
    fn structured_prompt(
        &self,
        messages: &[serde_json::Value],
        tools: &[serde_json::Value],
    ) -> Result<Option<Vec<u32>>> {
        Ok(Some(self.0.encode(&self.0.render_tools(messages, tools)?)?))
    }
    fn prompt(&self, messages: &[(String, String)]) -> Result<Vec<u32>> {
        self.0.encode(&self.0.render(messages)?)
    }
    fn decode(&self, ids: &[u32]) -> Result<String> {
        self.0.decode(ids)
    }
    fn eos(&self) -> u32 {
        self.0.eos()
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        !args.id.is_empty() && (1..=1024).contains(&args.queue),
        "invalid model ID or queue size"
    );
    ensure!(
        args.listen.ip().is_loopback(),
        "only loopback listeners are supported"
    );
    let (model, mut session) = args.session.load(&args.model)?;
    let model = Local(model);
    let server = tiny_http::Server::http(args.listen).map_err(anyhow::Error::from_boxed)?;
    eprintln!("Listening at http://{}/v1", server.server_addr());
    tnsr_serve::serve(server, &args.id, &model, session.as_mut(), args.queue)
}
