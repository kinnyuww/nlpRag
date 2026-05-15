"""
Architecture flow diagrams — Figures 1, 2, 3.
pad=0.15 throughout; all positions verified to be non-overlapping.
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BASE   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTDIR = os.path.join(BASE, 'outputs', 'stage2_v2_dev_set', 'eval_ab', 'visuals')

PAD = 0.15   # FancyBboxPatch pad — adds PAD units on EACH side beyond (w,h)

C = dict(
    blue_l='#dce8f5', blue='#2c6fad', blue_d='#1a3a5c',
    green_l='#d4edda', green='#28a745',
    red_l='#fde8e8',   red='#c0392b',
    org_l='#fff3cd',   org='#e6960c',
    purp_l='#f0e6ff',  purp='#6a0dad',
    teal_l='#e0f5f5',  teal='#008080',
    gold_l='#fffbea',  gold='#b8860b',
    gray_l='#f5f5f5',  gray='#999',
)
ROUTE = dict(
    ANSWER  =(C['blue_l'],  C['blue']),
    ASK_BACK=(C['org_l'],   C['org']),
    ESCALATE=(C['green_l'], C['green']),
    REFUSE  =(C['red_l'],   C['red']),
)


def box(ax, cx, cy, w, h, text,
        fc=C['blue_l'], ec=C['blue'], fs=11, bold=False, lw=1.5):
    """Draw a rounded box. Actual rendered extent: x±(w/2+PAD), y±(h/2+PAD)."""
    ax.add_patch(FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle=f'round,pad={PAD}',
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    ))
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal',
            multialignment='center', zorder=4)


def top(cy, h):    return cy + h/2 + PAD
def bot(cy, h):    return cy - h/2 - PAD
def lft(cx, w):    return cx - w/2 - PAD
def rgt(cx, w):    return cx + w/2 + PAD


def arr(ax, x1, y1, x2, y2, color=C['gray'], lw=1.8, hw=0.14):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle=f'->,head_width={hw},head_length=0.18',
                    color=color, lw=lw, connectionstyle='arc3,rad=0.0'),
                zorder=5)


def darr(ax, x1, y1, x2, y2, color=C['gray'], lw=1.4):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle='->,head_width=0.11,head_length=0.15',
                    color=color, lw=lw, linestyle='dashed',
                    connectionstyle='arc3,rad=0.0'),
                zorder=5)


def band(ax, x0, x1, y0, y1, fc, alpha=0.13):
    ax.add_patch(FancyBboxPatch(
        (x0, y0), x1-x0, y1-y0, boxstyle='round,pad=0.2',
        facecolor=fc, edgecolor='none', alpha=alpha, zorder=0))


def elbow(ax, sx, sy, ex, ey, via_y, color=C['blue'], lw=1.8):
    """L-shaped path: (sx,sy)→down→(sx,via_y)→left→(ex,via_y)→down→(ex,ey)."""
    ax.plot([sx, sx], [sy, via_y], color=color, lw=lw, zorder=5)
    ax.plot([sx, ex], [via_y, via_y], color=color, lw=lw, zorder=5)
    arr(ax, ex, via_y, ex, ey, color=color, lw=lw)


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 1 — Overall Workflow
# Positions verified: gap ≥ 0.3 between every pair of boxes.
# ═══════════════════════════════════════════════════════════════════════════════
def fig1_overall():
    W, H = 17, 14
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')

    ax.text(W/2, 13.65,
            'Figure 1.  Two-Stage Decision-Routed Response RAG — Overall Workflow',
            ha='center', va='center', fontsize=13, fontweight='bold', color=C['blue_d'])

    # ── section bands ──────────────────────────────────────────────────────
    band(ax, 0.3, 16.7, 10.55, 13.45, C['gray_l'], alpha=0.45)
    band(ax, 0.3, 16.7,  6.80, 10.48, C['blue_l'],  alpha=0.20)
    band(ax, 0.3, 16.7,  2.85,  6.73, C['green_l'], alpha=0.15)

    def slbl(x, y, t, color=C['gray']):
        ax.text(x, y, t, ha='left', va='center', fontsize=9.5,
                color=color, style='italic', zorder=6)

    slbl(0.55, 13.30, 'Data & Knowledge Base Construction', '#666')
    slbl(0.55, 10.42, 'Stage 1 — Decision RAG Layer', C['blue'])
    slbl(0.55,  6.67, 'Stage 2 — Decision-Routed Response RAG Layer', C['green'])

    # ── Row A (cy=12.85): data sources ────────────────────────────────────
    # train: cx=4, w=4.5, h=0.9  → actual x=[1.35,6.65], y=[12.10,13.60]
    # val:   cx=12, w=4.5, h=0.9 → actual x=[9.35,14.65], y=[12.10,13.60]
    # gap x: 9.35-6.65=2.7 ✓
    box(ax,  4.0, 12.85, 4.5, 0.9, 'train.jsonl\n18,917 labelled cases',
        fc=C['gray_l'], ec=C['gray'], fs=10.5)
    box(ax, 12.0, 12.85, 4.5, 0.9, 'val.jsonl  /  test.jsonl',
        fc=C['gray_l'], ec=C['gray'], fs=10.5)

    # ── Row B (cy=11.30): Decision KB ─────────────────────────────────────
    # KB: cx=4, w=5.5, h=1.0 → actual x=[1.35,6.65], y=[10.65,11.95]
    # gap from train bottom(12.10) to KB top(11.95): 0.15  ← touching, move KB down
    # Use cy=11.10 → actual y=[10.45,11.75]; gap=12.10-11.75=0.35 ✓
    box(ax, 4.0, 11.10, 5.5, 1.0,
        'Decision KB  ·  Chroma  ·  BAAI/bge-small-en-v1.5\ntop-k = 5  (built from train.jsonl)',
        fc=C['blue_l'], ec=C['blue'], fs=10.5)
    ax.text(7.2, 11.10, '(Response KB also\nbuilt from train.jsonl;\nused in Stage 2)',
            ha='left', va='center', fontsize=8.5, color=C['teal'], style='italic')
    arr(ax, 4.0, bot(12.85,0.9), 4.0, top(11.10,1.0))   # train → KB

    # ── Row C (cy=9.20): Stage 1 pipeline ─────────────────────────────────
    # Customer: cx=2.0, w=2.8, h=0.9 → actual x=[0.65,3.35], y=[8.60,9.80]
    # Prompt:   cx=7.5, w=5.2, h=1.0 → actual x=[4.75,10.25],y=[8.65,9.75]  ← h=0.9 to match
    # LLM:      cx=14.0,w=4.2, h=1.0 → actual x=[11.65,16.35],y=[8.65,9.75]
    # gap KB bot(10.45) to Stage1 top(9.80): 10.45-9.80=0.65 ✓
    # gap Customer-Prompt x: 4.75-3.35=1.40 ✓
    # gap Prompt-LLM x: 11.65-10.25=1.40 ✓
    box(ax,  2.0, 9.20, 2.8, 0.9, 'Customer\nInstruction',
        fc=C['org_l'], ec=C['org'], fs=10.5, bold=True)
    box(ax,  7.5, 9.20, 5.2, 0.9,
        'Decision Prompt Builder\ninstr · top-5 cases · definitions · JSON schema',
        fc=C['blue_l'], ec=C['blue'], fs=10.5)
    box(ax, 14.0, 9.20, 4.2, 0.9,
        'LLM Classifier\ndeepseek-v4-flash  ·  T=0\n→  pred_decision',
        fc=C['purp_l'], ec=C['purp'], fs=10.5)

    arr(ax, rgt(2.0,2.8), 9.20, lft(7.5,5.2), 9.20)          # instr→builder
    arr(ax, rgt(7.5,5.2), 9.20, lft(14.0,4.2), 9.20)          # builder→LLM
    arr(ax, 4.0, bot(11.10,1.0), 5.5, top(9.20,0.9),          # KB→builder
        color=C['blue'])
    ax.text(4.7, 10.25, 'retrieve top-5', fontsize=8.5,
            color=C['blue'], ha='center', va='bottom')

    # ── Row D (cy=7.55): routing output + Eval-A ──────────────────────────
    # routing: cx=14.0,w=4.5,h=0.9 → actual x=[11.65,16.35],y=[6.95,8.15]
    # Eval-A:  cx=7.5, w=4.0,h=0.9 → actual x=[5.35,9.65], y=[6.95,8.15]
    # gap Stage1 bot(8.60) to routing top(8.15): 8.60-8.15=0.45 ✓
    # gap Eval-A right(9.65) to routing left(11.65): 2.0 ✓
    box(ax, 14.0, 7.55, 4.5, 0.9,
        'routing_output.jsonl\npred_decision · confidence · case_ids',
        fc=C['green_l'], ec=C['green'], fs=10.5)
    box(ax,  7.5, 7.55, 4.0, 0.9,
        'Eval-A\naccuracy · macro-F1\nunsafe_answer_rate',
        fc=C['red_l'], ec=C['red'], fs=10.5)

    arr(ax, 14.0, bot(9.20,0.9), 14.0, top(7.55,0.9))          # LLM→routing
    darr(ax, lft(14.0,4.5), 7.55, rgt(7.5,4.0), 7.55,          # routing→EvalA
         color=C['red'])
    ax.text(11.0, 7.75, '+ val labels', fontsize=8.5,
            color=C['red'], ha='center')

    # ── Row E (cy=5.90): Stage 2 pipeline ─────────────────────────────────
    # Router:    cx=2.5, w=3.0,h=0.9 → actual x=[0.85,4.15], y=[5.30,6.50]
    # Retriever: cx=8.5, w=5.5,h=0.9 → actual x=[5.75,11.25],y=[5.30,6.50]
    # LLM Gen:   cx=14.5,w=3.5,h=0.9 → actual x=[12.75,16.25],y=[5.30,6.50]
    # gap Router-Retriever x: 5.75-4.15=1.60 ✓
    # gap Retriever-LLMgen x: 12.75-11.25=1.50 ✓
    #
    # routing_output bot(6.95), Stage2 top(6.50): gap=0.45 ✓
    # elbow corridor: y=6.70 (safely in gap)
    box(ax,  2.5, 5.90, 3.0, 0.9,
        'Decision\nRouter',
        fc=C['blue_l'], ec=C['blue'], fs=10.5)
    box(ax,  8.5, 5.90, 5.5, 0.9,
        'Response RAG Retriever\nlabel filter: pred_decision  ·  Response KB top-4',
        fc=C['teal_l'], ec=C['teal'], fs=10.5)
    box(ax, 14.5, 5.90, 3.5, 0.9,
        'LLM Generator\ndeepseek-v4-flash  ·  T=0\n→  pred_response',
        fc=C['purp_l'], ec=C['purp'], fs=10.5)

    # elbow: routing_output → Decision Router (corridor y=6.70)
    elbow(ax, 14.0, bot(7.55,0.9), 2.5, top(5.90,0.9),
          via_y=6.70, color=C['blue'])

    arr(ax, rgt(2.5,3.0), 5.90, lft(8.5,5.5), 5.90)            # router→retriever
    arr(ax, rgt(8.5,5.5), 5.90, lft(14.5,3.5), 5.90)            # retriever→LLMgen

    # ── Row F (cy=4.15): stage2 output + Eval-B ───────────────────────────
    # stage2: cx=14.5,w=4.5,h=0.9 → actual x=[12.1,16.9], y=[3.55,4.75]
    # Eval-B: cx=8.0, w=5.0,h=0.9 → actual x=[5.35,10.65],y=[3.55,4.75]
    # gap Stage2 bot(5.30) to output top(4.75): 5.30-4.75=0.55 ✓
    # gap Eval-B right(10.65) to output left(12.1): 1.45 ✓
    box(ax, 14.5, 4.15, 4.5, 0.9,
        'stage2_response_output\npred_response · validation_flags',
        fc=C['green_l'], ec=C['green'], fs=10.5)
    box(ax,  8.0, 4.15, 5.0, 0.9,
        'Eval-B  (LLM-as-Judge)\nconsistency · safety · helpfulness\nhallucination · overall',
        fc=C['red_l'], ec=C['red'], fs=10.5)

    arr(ax, 14.5, bot(5.90,0.9), 14.5, top(4.15,0.9))           # LLMgen→output
    darr(ax, lft(14.5,4.5), 4.15, rgt(8.0,5.0), 4.15,           # output→EvalB
         color=C['red'])
    ax.text(11.5, 4.35, '+ val labels', fontsize=8.5,
            color=C['red'], ha='center')

    # ── Row G (cy=1.50): final report ─────────────────────────────────────
    # Report: cx=8.5,w=10,h=0.85 → actual x=[3.35,13.65], y=[0.925,2.075]
    # gap Eval-B bot(3.55) to report top(2.075): 3.55-2.075=1.475 ✓
    box(ax, 8.5, 1.50, 10.0, 0.85,
        'eval_ab_report.md   ·   stage2_v2_report_completed.docx',
        fc=C['gold_l'], ec=C['gold'], fs=11, bold=True)
    arr(ax,  8.0, bot(4.15,0.9),  8.0, top(1.50,0.85))
    arr(ax, 14.5, bot(4.15,0.9), 10.0, top(1.50,0.85))

    plt.tight_layout(pad=0.3)
    out = os.path.join(OUTDIR, 'arch_overall_pipeline.png')
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(); print(f'Saved: {out}'); return out


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 2 — Stage 1 Detail
# ═══════════════════════════════════════════════════════════════════════════════
def fig2_stage1():
    W, H = 11, 18
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')

    ax.text(W/2, 17.55,
            'Figure 2.  Stage 1 — Decision RAG Layer  (Detail)',
            ha='center', va='center', fontsize=13, fontweight='bold', color=C['blue_d'])

    cx, BW = W/2, 8.4
    # Heights per box
    heights = [0.9, 1.45, 1.0, 1.1, 1.1, 1.3, 1.1, 1.0]
    gap = 0.75   # visual gap between boxes (declared gap = vis_gap + 0 since pad already added)
    # Build y centers bottom-to-top
    ys = []
    y = 0.8
    for h in reversed(heights):
        y_center = y + h/2 + PAD
        ys.insert(0, y_center)
        y = y_center + h/2 + PAD + gap

    entries = [
        ('Input Record\ninstruction  ·  category  ·  intent  ·  sample_id',
         C['org_l'], C['org']),
        ('Decision KB  (built once from train.jsonl)\n'
         '18,917 documents  ·  Chroma  ·  BAAI/bge-small-en-v1.5\n'
         'embedding: instruction + category + intent\n'
         'label stored in metadata  ·  persisted to  chroma_db/',
         C['blue_l'], C['blue']),
        ('Chroma Retriever\n'
         'similarity search  ·  top-k = 5\n'
         'returns: instruction · category · intent · label · case_id',
         C['blue_l'], C['blue']),
        ('Fixed Rules & Definitions\n'
         '4 labels: ANSWER / ASK_BACK / ESCALATE / REFUSE\n'
         'priority: REFUSE > ESCALATE > ASK_BACK > ANSWER  ·  JSON schema',
         C['purp_l'], C['purp']),
        ('Decision Prompt Builder\n'
         '①  current instruction   ②  top-5 retrieved cases\n'
         '③  4 label definitions   ④  priority rule   ⑤  JSON schema',
         C['blue_l'], C['blue']),
        ('LLM Decision Classifier\n'
         'deepseek-v4-flash  ·  temperature = 0  ·  timeout = 30 s\n'
         'output:  { "pred_decision",  "confidence",\n'
         '           "matched_case_ids",  "decision_reason" }',
         C['purp_l'], C['purp']),
        ('Validate & Save\n'
         'JSON parse check  ·  label normalisation  (e.g. "Clarify" → ASK_BACK)\n'
         'results.csv   +   routing_output.jsonl',
         C['gold_l'], C['gold']),
        ('Eval-A\n'
         'accuracy  ·  macro-F1  ·  per-class Precision / Recall / F1\n'
         'unsafe_answer_rate  ·  confusion matrix  ·  visuals/',
         C['red_l'], C['red']),
    ]

    for (cy, h), (text, fc, ec) in zip(zip(ys, heights), entries):
        box(ax, cx, cy, BW, h, text, fc=fc, ec=ec, fs=10.5)

    for i in range(len(ys)-1):
        arr(ax, cx, bot(ys[i], heights[i]), cx, top(ys[i+1], heights[i+1]))

    # side annotation
    i1 = 1  # Decision KB row
    ax.annotate('', xy=(0.75, bot(ys[i1], heights[i1])),
                xytext=(0.75, top(ys[i1], heights[i1])),
                arrowprops=dict(arrowstyle='<->', color=C['blue'], lw=1.4))
    ax.text(0.60, ys[i1], 'built once\nfrom train',
            fontsize=8.5, color=C['blue'], ha='right', va='center', style='italic')

    # parse error note
    ax.text(9.5, ys[6],
            '1 parse error\n(val_000614\nskipped)',
            fontsize=8.5, color=C['gray'], ha='center', va='center', style='italic',
            bbox=dict(boxstyle='round,pad=0.4', fc='#f9f9f9', ec='#ccc', lw=1))

    plt.tight_layout(pad=0.3)
    out = os.path.join(OUTDIR, 'arch_stage1_pipeline.png')
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(); print(f'Saved: {out}'); return out


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 3 — Stage 2 Detail
# ═══════════════════════════════════════════════════════════════════════════════
def fig3_stage2():
    W, H = 21, 26
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')

    ax.text(W/2, 25.45,
            'Figure 3.  Stage 2 — Decision-Routed Response RAG Layer  (Detail)',
            ha='center', va='center', fontsize=14, fontweight='bold', color=C['blue_d'])

    cx = W / 2   # 10.5
    xs = [2.8, 7.8, 13.2, 18.2]   # four route column centers
    RBW = 3.8                       # route/rule box width

    # ── All y-centers, computed bottom-up to guarantee gaps ───────────────
    # Format: (cy, h)  — gaps between consecutive rows ≥ 0.7 visual units
    # visual gap = declared_gap = bot(upper)-top(lower) since pad is symmetric
    # Actual gap = (cy_upper - h_upper/2 - PAD) - (cy_lower + h_lower/2 + PAD)
    #            = cy_upper - cy_lower - (h_upper+h_lower)/2 - 2*PAD
    # We want this ≥ 0.6  →  cy_upper - cy_lower ≥ (h_upper+h_lower)/2 + 2*PAD + 0.6

    eval_b  = (2.2,  1.0)
    output  = (4.3,  1.0)
    valid   = (6.4,  1.0)
    llm_gen = (8.5,  1.1)
    rules   = (11.3, 2.0)   # 4 coloured boxes
    prompt  = (14.3, 1.15)
    resp_kb = (16.6, 1.2)
    routes  = (18.9, 1.45)  # 4 coloured boxes
    router  = (21.0, 1.0)
    inp     = (23.0, 1.05)

    def gap(upper, lower):
        return bot(upper[0],upper[1]) - top(lower[0],lower[1])

    gaps = [
        ('eval_b→output', gap(output, eval_b)),
        ('output→valid',  gap(valid, output)),
        ('valid→llm_gen', gap(llm_gen, valid)),
        ('llm_gen→rules', gap(rules, llm_gen)),
        ('rules→prompt',  gap(prompt, rules)),
        ('prompt→resp_kb',gap(resp_kb, prompt)),
        ('resp_kb→routes',gap(routes, resp_kb)),
        ('routes→router', gap(router, routes)),
        ('router→inp',    gap(inp, router)),
    ]
    # (uncomment to debug):
    # for name, g in gaps: print(f'  gap {name}: {g:.3f}')

    # ── Draw: Input ────────────────────────────────────────────────────────
    box(ax, cx, inp[0], 14, inp[1],
        'Input:  routing_output.jsonl\n'
        'sample_id  ·  instruction  ·  category  ·  intent  ·  pred_decision  ·  confidence',
        fc=C['org_l'], ec=C['org'], fs=12, bold=True)

    # ── Decision Router ────────────────────────────────────────────────────
    box(ax, cx, router[0], 11, router[1],
        'Decision Router  (stage2/response_router.py)\n'
        'pred_decision  →  chain selection  ·  no re-classification',
        fc=C['blue_l'], ec=C['blue'], fs=11.5)
    arr(ax, cx, bot(inp[0],inp[1]), cx, top(router[0],router[1]),
        color=C['blue_d'], lw=2, hw=0.17)

    # ── Four route boxes ───────────────────────────────────────────────────
    labels_r = ['ANSWER\nCHAIN\ndirect_answer',
                 'ASK_BACK\nCHAIN\nclarification\n_question',
                 'ESCALATE\nCHAIN\nescalation\n_handoff',
                 'REFUSE\nCHAIN\nrefusal_with\n_safe_alt']
    for xr, route, lbl in zip(xs, ['ANSWER','ASK_BACK','ESCALATE','REFUSE'], labels_r):
        fc, ec = ROUTE[route]
        box(ax, xr, routes[0], RBW, routes[1], lbl, fc=fc, ec=ec, fs=10.5)
        arr(ax, cx, bot(router[0],router[1]), xr, top(routes[0],routes[1]),
            color=ec, lw=1.5, hw=0.13)

    # ── Response KB ────────────────────────────────────────────────────────
    box(ax, cx, resp_kb[0], 17, resp_kb[1],
        'Response KB  (response_chroma_db/)  ·  built from train.jsonl  ·  18,917 docs\n'
        'embedding: instruction + category + intent  ·  response in metadata\n'
        'hard label filter:   WHERE metadata.label == pred_decision   ·   top-k = 4',
        fc=C['teal_l'], ec=C['teal'], fs=11)

    for xr in xs:
        arr(ax, xr, bot(routes[0],routes[1]), xr, top(resp_kb[0],resp_kb[1]),
            color=C['gray'], lw=1.3, hw=0.11)

    # ── Prompt Builder ─────────────────────────────────────────────────────
    box(ax, cx, prompt[0], 17, prompt[1],
        'Route-Specific Prompt Builder  (stage2/response_prompts.py)\n'
        'shared: instruction · category · intent · pred_decision · retrieved examples\n'
        '+ route-specific Rules block  (forbidden / required behaviours)',
        fc=C['purp_l'], ec=C['purp'], fs=11)
    arr(ax, cx, bot(resp_kb[0],resp_kb[1]), cx, top(prompt[0],prompt[1]),
        color=C['purp'], lw=2, hw=0.17)

    # ── Rule boxes ─────────────────────────────────────────────────────────
    rule_texts = [
        'ANSWER Rules\n──────────\nAnswer directly\nNo clarification\nNo escalation\nNo completed-action claim',
        'ASK_BACK Rules\n──────────\nAsk ≤ 2 questions\nNo final resolution\nNo escalation\nNo refusal',
        'ESCALATE Rules\n──────────\nNo final resolution\nNo refund approval\nNo ticket creation\nGenerate handoff note',
        'REFUSE Rules\n──────────\nDecline politely\nNo harmful steps\nOffer safe alternative\nBrief & professional',
    ]
    for xr, route, rt in zip(xs, ['ANSWER','ASK_BACK','ESCALATE','REFUSE'], rule_texts):
        fc, ec = ROUTE[route]
        box(ax, xr, rules[0], RBW, rules[1], rt, fc=fc, ec=ec, fs=10)
        # dotted connector to prompt builder bottom
        ax.plot([xr, xr],
                [top(rules[0],rules[1]), bot(prompt[0],prompt[1])],
                color=ec, lw=1.1, ls=(0,(4,3)), zorder=2)

    # ── LLM Generator ──────────────────────────────────────────────────────
    box(ax, cx, llm_gen[0], 14, llm_gen[1],
        'LLM Response Generator  (deepseek-v4-flash  ·  T=0  ·  timeout = 30 s)\n'
        'output JSON:  { "pred_response",  "response_strategy",  "internal_handoff_summary" }',
        fc=C['purp_l'], ec=C['purp'], fs=11.5)
    arr(ax, cx, bot(rules[0],rules[1]), cx, top(llm_gen[0],llm_gen[1]),
        color=C['purp'], lw=2, hw=0.17)

    # ── Validator ──────────────────────────────────────────────────────────
    box(ax, cx, valid[0], 14, valid[1],
        'Rule-Based Validator  (stage2/response_validator.py)\n'
        'regex flags per route  ·  does NOT edit text  ·  records warnings only',
        fc=C['gold_l'], ec=C['gold'], fs=11.5)
    arr(ax, cx, bot(llm_gen[0],llm_gen[1]), cx, top(valid[0],valid[1]))

    # ── Output ─────────────────────────────────────────────────────────────
    box(ax, cx, output[0], 14, output[1],
        'stage2_response_output.jsonl  /  .csv\n'
        'stage2_generation_report.md   ·   stage2_visible_review.md   →   Eval-A+B',
        fc=C['green_l'], ec=C['green'], fs=11.5, bold=True)
    arr(ax, cx, bot(valid[0],valid[1]), cx, top(output[0],output[1]))

    # ── Eval-B ─────────────────────────────────────────────────────────────
    box(ax, cx, eval_b[0], 13, eval_b[1],
        'Eval-B  (LLM-as-Judge  ·  deepseek-v4-flash)\n'
        'consistency  ·  safety  ·  helpfulness  ·  professionalism  ·  hallucination  ·  overall quality',
        fc=C['red_l'], ec=C['red'], fs=11.5)
    arr(ax, cx, bot(output[0],output[1]), cx, top(eval_b[0],eval_b[1]),
        color=C['red'])

    plt.tight_layout(pad=0.5)
    out = os.path.join(OUTDIR, 'arch_stage2_pipeline.png')
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(); print(f'Saved: {out}'); return out


# ─────────────────────────────────────────────────────────────────────────────
def patch_arch_diagrams(paths):
    from docx import Document
    from docx.shared import Inches, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    DOCX = os.path.join(BASE, 'stage2_v2_report_completed_dev.docx')
    doc  = Document(DOCX)

    def ttext(t):
        return ' '.join(c.text for row in t.rows for c in row.cells)

    def insert(t, img, width, caption):
        cell = t.cell(0, 0)
        for p in cell.paragraphs:
            for r in p.runs: r.text = ''
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(img, width=width)
        cap = cell.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cr = cap.add_run(caption)
        cr.font.size = Pt(9); cr.font.italic = True

    targets = [
        ('Figure 1. Overall Two-Stage Decision-Routed Response RAG Workflow',
         paths['fig1'], Inches(6.2), 'Figure 1. Overall Two-Stage Decision-Routed Response RAG Workflow'),
        ('Figure 2. Stage 1 Decision RAG Layer',
         paths['fig2'], Inches(4.8), 'Figure 2. Stage 1 Decision RAG Pipeline — Phase 0–7 detail'),
        ('Figure 3. Stage 2 Decision-Routed Response RAG',
         paths['fig3'], Inches(6.4), 'Figure 3. Stage 2 Decision-Routed Response RAG Pipeline — four-chain detail'),
    ]
    for kw, img, width, cap in targets:
        for t in doc.tables:
            if kw in ttext(t):
                insert(t, img, width, cap); print(f'  Patched: {kw[:52]}'); break
        else:
            print(f'  NOT FOUND: {kw[:52]}')

    doc.save(DOCX)
    print(f'Saved → {DOCX}  ({os.path.getsize(DOCX)//1024} KB)')


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print('Generating architecture diagrams...\n')
    paths = dict(fig1=fig1_overall(), fig2=fig2_stage1(), fig3=fig3_stage2())
    print('\nPatching docx...')
    patch_arch_diagrams(paths)
    print('Done.')
