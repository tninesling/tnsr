"""Render the December GRPO design with selectable text and vector figures."""
from math import atan2, cos, sin, pi
from pathlib import Path
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT/"output/pdf/tnsr-rust-rl-design.pdf"
PDF.parent.mkdir(exist_ok=True, parents=True)
W,H=612,810
for name, path in [
    ("reg","noto/NotoSans-Regular"), ("bold","noto/NotoSans-Bold"),
    ("serif","noto/NotoSerif-Regular"), ("mono","dejavu/DejaVuSansMono"),
    ("mBold","dejavu/DejaVuSansMono-Bold")
]:
    fm.registerFont(TTFont(name, "/usr/share/fonts/truetype/"+path+".ttf"))
c=canvas.Canvas(str(PDF),pagesize=(W,H),pageCompression=1)
c.setTitle("Training a Rust agent with verified rewards | tnsr")
c.setAuthor("tnsr / Local model research")
ink="#102E32"; teal="#026B62"; mint="#BBF2CD"; rust="#B74021"; amber="#FFAE78"
muted="#415F61"; rule="#CBD9D5"; wash="#E6F2EC"; warm="#FBE9DB"; paper="#FAFAF6"
white="#FFFFFF"; light="#C4DDDA"; dark="#183F42"
def fill(s): c.setFillColor(HexColor(s))
def box(x,y,w,h,col,r=0):
    fill(col)
    c.roundRect(x,H-y-h,w,h,r,stroke=0,fill=1)
def ln(x,y,x2,y2,col=rule,sw=1):
    c.setStrokeColor(HexColor(col)); c.setLineWidth(sw)
    c.line(x,H-y,x2,H-y2)
def dot(x,y,r,col):
    fill(col); c.circle(x,H-y,r,fill=1,stroke=0)
def txt(x,y,s,f="reg",sz=10.5,col=ink,align="left",limit=None):
    width=fm.stringWidth(s,f,sz)
    if limit and width>limit+.1: raise ValueError((s,width,limit))
    x-=width*{"left":0,"center":.5,"right":1}[align]
    if x<0 or x+width>W+.5 or y>H: raise ValueError((x,y,s))
    c.setFont(f,sz);fill(col);c.drawString(x,H-y,s)
def para(x,y,s,w,sz=10.8,col=muted,leading=16,f="reg",end=None):
    for line in simpleSplit(s,f,sz,w):
        txt(x,y,line,f,sz,col,limit=w); y+=leading
    if end and y-leading>end: raise ValueError((s,y-leading,end))
    return y
def label(x,y,s,col=teal):
    txt(x,y,s,"mBold",9,col)
def tip(x,y,a,col):
    p=c.beginPath();p.moveTo(x,H-y)
    for d in (.46,-.46):p.lineTo(x-7*cos(a+d),H-y+7*sin(a+d))
    p.close();fill(col);c.drawPath(p,fill=1,stroke=0)
def arrow(x,y,u,v,col=teal,sw=1.6):
    ln(x,y,u,v,col,sw);tip(u,v,atan2(v-y,u-x),col)
def curve(x,y,x1,y1,x2,y2,x3,y3,col,sw=1.5,head=False):
    c.setStrokeColor(HexColor(col));c.setLineWidth(sw)
    c.bezier(x,H-y,x1,H-y1,x2,H-y2,x3,H-y3)
    if head:tip(x3,y3,atan2(y3-y2,x3-x2),col)
def node(x,y,w,h,a,b=None,bg=wash,fg=ink):
    box(x,y,w,h,bg,6)
    txt(x+w/2,y+h/2+(-3 if b else 4),a,"bold",10.8,fg,"center",w-8)
    if b:txt(x+w/2,y+h/2+13,b,"reg",9,fg,"center",w-8)
def start(n,cat,title,sub):
    box(0,0,W,H,paper)
    c.bookmarkPage("p"+str(n)); c.addOutlineEntry(title,"p"+str(n))
    label(42,36,"tnsr   /   RUST AGENT     +     DESIGN  01")
    txt(570,36,cat,"mBold",9,rust,"right")
    ln(42,51,570,51)
    txt(42,95,title,"bold",25.5,ink,limit=530)
    para(42,122,sub,525,11.2,muted,16,end=155)
def end(n):
    ln(42,762,570,762)
    txt(42,784,"LOCAL MODEL RESEARCH    /    DEC 19, 2026","mono",8.5,muted)
    txt(570,784,f"VERIFIED REWARDS     {n:02} / 09","mBold",8.5,teal,"right")
    c.showPage()
def subhead(x,y,s):
    txt(x,y,s,"bold",14.3,ink)
def note(y,title,s,h=82):
    box(42,y,528,h,wash,6);box(42,y,3.4,h,teal)
    txt(57,y+21,title,"bold",11,teal)
    para(57,y+39,s,493,10,ink,14,end=y+h-8)
def table(y,headers,widths,rows,rh=33,sz=9.5):
    assert sum(widths)==528
    box(42,y,528,27,ink)
    x=42
    for h,w in zip(headers,widths):
        txt(x+9,y+17,h,"bold",9.2,white,limit=w-14);x+=w
    y+=27
    for i,row in enumerate(rows):
        if i%2==0:box(42,y,528,rh,wash)
        x=42
        for j,(t,w) in enumerate(zip(row,widths)):
            txt(x+9,y+rh/2+3,t,"bold" if j==0 else "reg",sz,ink,limit=w-14)
            x+=w
        y+=rh
    ln(42,y,570,y)
    return y

def cover():
    c.bookmarkPage("p1"); c.addOutlineEntry("Training a Rust agent","p1")
    box(0,0,W,H,paper);box(0,0,W,467,ink)
    label(42,39,"tnsr    /    MODEL DESIGN    01",mint)
    txt(570,39,"19 DEC 2026","mono",10,light,"right")
    ln(42,55,570,55,"#456467")
    txt(42,119,"Training a Rust agent","bold",39,white)
    txt(42,169,"with verified rewards","serif",37,mint)
    para(44,207,"Can a small decoder learn to change its code when a requirement changes? A controlled experiment on one GPU.",490,13.1,light,19)
    # One prompt fans out to eight sampled actions. Only three pass the verifier.
    for i in range(8):
        y=282+18*i
        passed=i in (1,4,6)
        col=mint if passed else "#698B8B"
        curve(109,345,144,345,165,y,214,y,col,1.5)
        ln(214,y,274,y,col,1.5)
        for j in range((i*3)%5+2): box(215+j*9,y-3,6,6,col,1)
        ln(274,y,343,y,col,1.5)
        dot(343,y,5,mint if passed else amber)
        if passed:curve(349,y,405,y,431,345,478,345,mint,2)
        else:curve(349,y,405,y,431,345,478,345,"#658B89",.75)
    dot(104,345,7,mint);dot(484,345,7,mint);arrow(493,345,547,345,mint,2)
    for x,t in ((43,"01  PROMPT"),(187,"02  SAMPLE"),(305,"03  VERIFY"),(454,"04  UPDATE")):
        label(x,444,t,light)
    label(42,502,"FIRST EXPERIMENT")
    txt(42,536,"Start from a supervised checkpoint.","bold",20)
    para(42,564,"Keep an unchanged copy. Sample several Rust implementations for each task and use hidden assertions to grade them. Update only when some attempts pass and others fail. Measure whether the next checkpoint solves both sides of a requirement change.",523,11.5,ink,17)
    ln(42,647,570,647)
    for x,k,v in [(42,"44.58M","decoder parameters"),(228,"32 × 8","prompts × samples"),(417,"2 rounds","first pilot budget")]:
        txt(x,692,k,"bold",21,teal)
        txt(x,715,v,"reg",10.4,muted)
    end(1)


def branches():
    start(2,"EXPERIMENT","What does RL add?","The primary comparison starts from identical weights. A second branch tests how much supervision is needed before the model can learn from its own attempts.")
    label(42,177,"01   /   CHECKPOINT LINEAGE")
    node(42,200,145,54,"Foundation","583.44M targets",ink,white)
    arrow(187,227,220,227)
    node(220,200,160,54,"Focused Rust","80.18M targets",ink,white)
    arrow(380,227,410,227)
    node(410,200,160,54,"RL only","Feasibility probe",warm,rust)
    arrow(300,254,300,281)
    node(220,281,160,55,"Supervised parent","Curriculum + paired",teal,white)
    ln(300,336,300,356,teal,1.6);ln(122,356,485,356,teal,1.6)
    for x in (122,300,485):arrow(x,356,x,378)
    node(42,378,160,56,"Frozen baseline","No further updates")
    node(220,378,160,56,"GRPO child","Fresh policy samples",ink,mint)
    node(400,378,170,56,"Verified SFT child","Train on passing answers")
    for x in (122,300,485):ln(x,434,x,455,teal,1.6)
    ln(122,455,485,455,teal,1.6);arrow(300,455,300,473)
    node(136,473,328,40,"Same development suite and decoding budget")
    subhead(42,551,"Why run all three comparisons?")
    para(42,574,"The frozen baseline measures what supervised fine-tuning (SFT) already taught. A sibling trained on the passing samples tests whether extra good examples alone explain any gain. Match tasks, sampled candidates and update budget, and report supervised token counts and elapsed time.",524,10.6,muted,15.6,end=636)
    note(655,"Keep the data experiment separate.","The expanded 80,000-example SFT pack changes both content and training volume. Give it a separate child of the focused model. Keep the first RL comparison on the original paired parent. The RL-only branch also starts from focused weights [2].",88)
    end(2)

def cycle():
    start(3,"TRAINING LOOP","One update, end to end","Group Relative Policy Optimization (GRPO) compares attempts on the same prompt. The group supplies the baseline, so the pilot needs no learned critic [1].")
    label(42,177,"02   /   ACTIVE POLICY AND FIXED REFERENCE")
    node(42,198,142,54,"Current policy","Checkpoint t",ink,white)
    node(232,198,145,54,"Sample Rust","8 bodies per prompt")
    node(424,198,146,54,"Sandboxed rustc","0 or 1 per attempt")
    arrow(184,225,232,225);arrow(377,225,424,225)
    arrow(497,252,497,320)
    txt(507,289,"Score","mBold",9,teal)
    node(424,320,146,54,"Filter groups","Passes and failures")
    node(232,320,145,54,"Clipped GRPO","One Adam step",teal,white)
    node(42,320,142,54,"Next policy","Checkpoint t + 1",ink,mint)
    arrow(424,347,377,347);arrow(232,347,184,347)
    arrow(113,320,113,252)
    txt(122,289,"Resample","mBold",9,teal)
    node(232,408,145,50,"Frozen parent","Token log probabilities",warm,rust)
    arrow(304,408,304,374,rust)
    para(399,424,"The KL penalty limits drift from this original checkpoint.",163,9.6,muted,14)
    para(42,414,"A tied group contributes no update. Record its outcome to tune the next prompt mix.",170,9.6,muted,14)
    ln(42,479,570,479)
    subhead(42,509,"Worked example")
    txt(42,530,"Three of eight candidates pass. Each circle represents one full response.","reg",10.5,muted)
    for i in range(8):
        x=69+i*67.5
        passed=i in (1,4,6)
        dot(x,562,14,teal if passed else warm)
        txt(x,566,"1" if passed else "0","mBold",11,white if passed else rust,"center")
        txt(x,597,"+1.29" if passed else "-0.77","mBold",10,teal if passed else rust,"center")
    para(42,623,"Subtract the group mean (0.375), then divide by the population standard deviation (0.484). The resulting advantage weights the sampled response tokens, including a sampled stop token. Prompt tokens and padding receive zero weight.",528,10.5,muted,15)
    note(678,"Two probability records serve different purposes.","The behavior policy supplies the old probability for the clipped ratio. The fixed parent supplies the reference probability for the KL penalty. Both use the sampling temperature.",68)
    end(3)


def curriculum():
    start(4,"REWARD DESIGN","Find tasks the model can learn from","The earlier 32M paired checkpoint sampled four solutions per training prompt. Useful variation appeared when the model could sometimes solve a task and sometimes fail.")
    label(42,177,"03   /   WHAT THE 32M PILOT MEASURED")
    txt(42,210,"Task set","bold",10,ink)
    txt(200,210,"Passing attempts","bold",10,ink)
    txt(570,210,"Mixed prompts","bold",10,ink,"right")
    for i,(name,n,d,m,g) in enumerate([("Familiar",215,216,1,54),("Intermediate",68,192,9,48),("Independent",0,80,0,20)]):
        y=241+47*i
        txt(42,y,name,"bold",11,ink)
        box(200,y-11,175,12,"#DBE6E2",3)
        if n:box(200,y-11,175*n/d,12,teal if i==1 else muted,3)
        txt(386,y,f"{n}/{d}","mBold",10.5,ink)
        txt(563,y,f"{m}/{g}","mBold",11,rust if i==1 else muted,"right")
    para(42,367,"The intermediate set yielded nine mixed prompts across three families. These are training diagnostics from small samples. Recheck the distribution on 45M before choosing a sustained training mix.",526,10.5,muted,15)
    ln(42,418,570,418)
    label(42,446,"04   /   PROPOSED DIFFICULTY RULE")
    node(42,470,133,58,"Familiar","576 reserved tasks")
    node(218,470,156,58,"Intermediate","576 variant prompts",teal,white)
    node(416,470,154,58,"Independent","4 levels × 2,500")
    arrow(218,499,175,499,rust);arrow(374,499,416,499,teal)
    txt(196,459,"<25%","mBold",9,rust,"center")
    txt(394,459,">75%","mBold",9,teal,"center")
    para(43,550,"Start in the middle. Move down when success falls below 25% and up when it exceeds 75%. Stay near the current level when outcomes vary. Watch the fraction of mixed groups separately from the mean pass rate [3].",523,10.6,muted,15.7)
    subhead(42,623,"What earns a reward?")
    para(42,646,"One point requires a valid Rust body that compiles and passes both public and hidden constant assertions. Compilation alone earns zero. Invalid syntax, wrong behavior and failure on held-back cases also earn zero.",524,10.5,ink,15.2)
    para(42,706,"Exclude timeout groups from updates. Treat sandbox or tool failures as infrastructure errors. Retain those distinctions in the logs so the policy cannot benefit from a broken checker.",524,10.4,muted,15,end=749)
    end(4)


def budget():
    start(5,"PILOT PROTOCOL","Bound the first GPU experiment","A short pilot establishes whether fresh trajectories, checkpoint continuity and evaluation work together. Scale only after inspecting both reward variation and quality.")
    table(169,["Setting","Initial value","Reason"],[148,112,268],[
        ("Prompt groups","32 per round","Use training-only prompts at one difficulty."),
        ("Candidates","8 per prompt","Sample 256 bodies before filtering."),
        ("Temperature","0.8","Match behavior and reference scoring."),
        ("Adam learning rate","0.000001","Keep optimizer moments across updates."),
        ("Ratio clip / norm cap","0.2 / 1.0","Bound the surrogate and gradient norm."),
        ("KL coefficient","0.01","Anchor responses to the initial parent."),
        ("Epochs per batch","1","Collect new on-policy data after each step."),
        ("First run","2 rounds","At most 512 candidates before review.")
    ],31,9.3)
    label(42,476,"05   /   DECISION SEQUENCE")
    node(42,498,135,54,"Probe","2 rounds",teal,white)
    node(236,498,138,54,"Review","10 rounds total")
    node(433,498,137,54,"Extend","100 rounds total")
    arrow(177,525,236,525);arrow(374,525,433,525)
    para(42,578,"Before extending, verify that the reference hash stays fixed, the behavior hash tracks the latest model and Adam advances only on real updates. Check for finite gradients, no timeouts driving rewards and usable groups from more than one task family.",524,10.6,muted,15.7)
    note(647,"A ceiling of 25,600 samples, with fewer useful updates","At 100 rounds, evaluate every ten. Stop for data leakage, checkpoint mismatches or nonfinite results. Pause for persistent all-tie rounds, loss of answer diversity or regressions in the original prompts. A round with no eligible groups is still a round.",96)
    end(5)


def repair():
    start(6,"AGENT BEHAVIOR","Measure the value of a second try","Start with one bounded repair turn. Give the policy the previous body and a compiler diagnostic or a failed public check. The model cannot see private test results.")
    label(42,173,"06   /   DEVELOPMENT ENVIRONMENT")
    node(42,194,141,54,"Propose body","Greedy attempt")
    node(235,194,141,54,"Public checks","Compile and verify",teal,white)
    node(429,194,141,54,"Private checks","Score only",ink,white)
    arrow(183,221,235,221);arrow(376,221,429,221)
    label(390,209,"PASS")
    node(235,299,141,52,"Feedback","One public failure",warm,rust)
    node(42,299,141,52,"Revise once","Same task and API",warm,rust)
    arrow(305,248,305,299,rust);arrow(235,325,183,325,rust)
    txt(316,276,"FAIL","mBold",9,rust)
    ln(113,299,113,274,rust,1.5);ln(113,274,261,274,rust,1.5);arrow(261,274,261,248,rust)
    arrow(499,248,499,299)
    node(429,299,141,52,"Stop","Record outcome")
    para(42,378,"No hidden failure triggers a retry. The checker uses an isolated compiler and constant assertions. It does not execute generated binaries. A second public failure ends the episode.",525,10.4,muted,15)
    ln(42,426,570,426)
    label(42,452,"07   /   ONE REQUIREMENT, TWO IMPLEMENTATIONS")
    box(42,470,528,124,ink,7)
    txt(59,495,"Include the lower endpoint only.","reg",10.7,light)
    txt(59,520,"x >= 15 && x < 22","mono",15,mint)
    txt(315,495,"Include the upper endpoint only.","reg",10.7,light)
    txt(315,520,"x > 15 && x <= 22","mono",15,amber)
    ln(59,539,550,539,"#4B6869")
    txt(59,565,"Test x = 15 and x = 22. Both boundary decisions must reverse.","reg",10.6,white)
    para(42,622,"In the earlier 45M short run, all eight successful requirement pairs involved interval boundaries. Testing several kinds of changes helps expose reliance on a single familiar pattern.",524,10.6,muted,15.5)
    note(676,"Later agent experiment","Compare direct code with bounded planning budgets of 64, 256 and 512 tokens at matched compute. Introduce repository tools only in a separate, isolated environment.",68)
    end(6)

def evaluation():
    start(7,"EVALUATION","Which behavior improved?","Score the unchanged parent and each candidate with the same tokenizer, prompts, compiler and decoding limits. Track the family breakdown so one learned pattern cannot hide weak transfer.")
    label(42,173,"08   /   GREEDY PAIRS SOLVED ON THE DEVELOPMENT PANEL")
    for i,(name,wins) in enumerate([("32M short",1),("32M two passes",0),("32M three passes",0),("45M short",8),("32M long",14)]):
        y=204+29*i
        txt(43,y,name,"bold",10,ink)
        for j in range(48):
            box(172+j*7.17,y-9,5.3,10,(rust if i==4 else teal) if j<wins else "#D7E2DB",1)
        txt(569,y,str(wins)+" / 48","mBold",10,ink,"right")
    para(42,349,"Short runs shared a 74.6M-target recipe. The longer 32M run used more pretraining and a different history. Compare model sizes only within the short runs. This panel informed training choices and remains development data.",527,10.4,muted,15.4)
    ln(42,402,570,402)
    subhead(42,433,"Read these signals together")
    for i,(k,v) in enumerate([
        ("Paired success","Primary metric. Both the paraphrase and changed behavior must pass. Record unchanged output and compile rates separately."),
        ("Sampling","The long 32M model passed 44/96 variants on its first sample and 62/96 with eight tries. Keep greedy scores and retries separate."),
        ("Retention","Long 32M scored 94/96 English agreement choices and 2.2634 nats per token on 100 Apollo references. Track both after RL."),
        ("Transfer","Lock a candidate before opening the 96-task panel of six unseen families. Keep the final test sealed during development.")]):
        y=466+i*47
        txt(42,y,k,"bold",10.6,teal)
        para(167,y,v,400,10.2,muted,14.5,end=y+30)
    note(655,"Why the repair score stands alone","On the 32M long parent, all 144 greedy attempts compiled. Of 47 public failures offered a retry, only one recovered. The paired score stayed at 14/48. Compare successes with the same tool budget, then repeat promising results across seeds.",89)
    end(7)


def objective():
    start(8,"IMPLEMENTATION","How a response changes the policy","The Rust trainer minimizes a clipped policy loss plus a sampled penalty for drifting away from the frozen reference. Compute both terms on response actions at temperature 0.8.")
    label(42,175,"09   /   ALIGNING THE ACTION TRACE")
    for i,(s,t) in enumerate([("BOS","prompt"),("…","prompt"),("FIM","prompt"),("x","action"),("+","action"),("1","action"),("EOS","action"),("PAD","pad")]):
        x=42+i*67
        bg=teal if t=="action" else ("#E1E7E2" if t=="prompt" else warm)
        box(x,197,58,36,bg,4)
        txt(x+29,220,s,"mBold",12,white if t=="action" else ink,"center")
        txt(x+29,254,"1" if t=="action" else "0","mBold",11,teal if t=="action" else muted,"center")
    para(42,279,"The binary mask above shows which predicted tokens contribute. The prompt ends at the fill marker. Include EOS only when sampled. Stop at the length cap without inventing a stop action. Each action has a behavior log probability and a reference log probability.",526,10.5,muted,15.7)
    box(42,346,528,142,ink,7)
    label(58,372,"LOSS PER GENERATED TOKEN",mint)
    for i,s in enumerate(["ratio = exp(logp_current - logp_behavior)",
                          "delta = logp_reference - logp_current",
                          "gain  = min(ratio * A, clip(ratio, 0.8, 1.2) * A)",
                          "loss  = -gain + 0.01 * (exp(delta) - delta - 1)"]):
        txt(58,401+i*22,s,"mono",11.3,white)
    para(42,513,"A is the standardized reward from page 3. Average first within a response, then over candidates, then over active prompt groups. Otherwise a long failed response could dominate a short correct solution.",525,10.6,muted,16)
    subhead(42,590,"What the first two rounds test")
    para(42,614,"At the start, behavior and reference are identical. In exact arithmetic the first ratio is one and the initial penalty is zero. With one epoch per batch, clipping mainly guards against scoring differences. Round two exercises the persistent optimizer and the now-distinct reference.",526,10.5,muted,15.5)
    note(684,"Checkpoint budget","Two FP32 moment arrays plus weights occupy about 510 MiB per 45M update. Retaining 100 successful updates takes roughly 50 GiB, before logs and sampled trajectories.",65)
    end(8)


def references():
    start(9,"OPERATIONS","Run locally and preserve the evidence","Use an isolated checkout, the frozen paired checkpoint and the verified training-only reward bank. The full control runs in its own service. Keep its trainer and inputs unchanged.")
    label(42,175,"10   /   STARTUP CHECKLIST")
    for i,(key,val) in enumerate([
        ("Freeze the parent","Wait for the control to finish. Verify the tokenizer and checkpoint, reserve the GPU and run the opt-in CUDA continuity test."),
        ("Measure first","Record parent pair accuracy and retention. Dry-run the launcher and confirm 32 prompts, 8 responses and a two-round limit."),
        ("Launch a child","Use a fresh directory. Each committed round records samples, scores, hashes and the checkpoint if an update occurred."),
        ("Review and resume","Compare the child to its parent. Resume from the original input with the same settings and a larger total round cap only after review.")]):
        y=207+i*55
        dot(54,y-3,10,teal)
        txt(54,y,str(i+1),"mBold",9,white,"center")
        txt(74,y,key,"bold",10.5,ink)
        para(211,y,val,355,10,muted,14,end=y+30)
    ln(42,412,570,412)
    subhead(42,442,"Where to look")
    para(42,465,"The companion runbook provides executable commands. CPU sampling and Rust verification share the host. CUDA performs policy updates. Profile generation, scoring and update times separately before estimating an extended run.",525,10.5,muted,15)
    for i,(a,b) in enumerate([("rl-2026-12-19/","Runbook, rehearsal and review files"),
                             ("dense45-2026-12-19/","Control, task banks and reward probes"),
                             ("loop-study-2026-12-18/full/","Matched short-run results")]):
        y=531+i*22
        txt(42,y,a,"mono",9.1,teal)
        txt(259,y,b,"reg",9.6,ink)
    txt(42,598,"Paths relative to ~/Documents/tnsr. Local data and generated code stay on this machine.","reg",9.2,muted)
    ln(42,618,570,618)
    label(42,643,"READING   /   CLICK A TITLE")
    for i,(a,b,url) in enumerate([
        ("[1]  DeepSeekMath","Group-relative policy optimization, section 4","2402.03300"),
        ("[2]  DeepSeek-R1","RL-only and supervised starting points","2501.12948"),
        ("[3]  DAPO","Dynamic sampling and tied groups","2503.14476")]):
        y=669+28*i
        txt(42,y,a,"bold",10.1,teal);txt(173,y,b,"reg",9.3,muted)
        txt(570,y,url,"mono",9,teal,"right")
        c.linkURL("https://arxiv.org/abs/"+url,(42,H-y-3,570,H-y+12),relative=0)
    end(9)


for page in (cover, branches, cycle, curriculum, budget, repair, evaluation, objective, references):
    page()
c.save()
