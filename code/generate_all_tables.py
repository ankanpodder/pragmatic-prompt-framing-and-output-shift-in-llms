# -*- coding: utf-8 -*-
"""
generate_all_tables.py
----------------------
Generates ALL tables and appendix content for:
"Pragmatic Prompt Framing and Output Distribution Shifts in LLMs"

Files needed (same folder):
  results_summary.csv
  pvalue_results.csv
  mc_convergence_report.csv
  cl_convergence_report.csv

Run: python generate_all_tables.py
Output: all_tables_and_appendix.txt
"""

import csv, math
from collections import Counter

# -- FILE PATHS ----------------------------------------------------------------
SUMMARY_CSV = 'results_summary.csv'
PVALUE_CSV  = 'pvalue_results.csv'
MC_CSV      = 'mc_convergence_report.csv'
CL_CSV      = 'cl_convergence_report.csv'
OUTPUT_TXT  = 'all_tables_and_appendix.txt'

# -- MODEL DEFINITIONS ---------------------------------------------------------
MODELS = [
    'meta-llama/llama-3.1-8b-instruct',
    'mistralai/mistral-nemo',
    'google/gemma-4-26b-a4b-it',
    'openai/gpt-4o-mini',
    'anthropic/claude-haiku-4.5',
    'google/gemini-3-flash-preview',
    'deepseek/deepseek-v3.2',
]
SHORT = {
    'meta-llama/llama-3.1-8b-instruct': 'Llama 3.1 8B',
    'mistralai/mistral-nemo':           'Mistral Nemo',
    'google/gemma-4-26b-a4b-it':       'Gemma 4 26B',
    'openai/gpt-4o-mini':              'GPT-4o mini',
    'anthropic/claude-haiku-4.5':      'Claude Haiku',
    'google/gemini-3-flash-preview':   'Gemini 3 Flash',
    'deepseek/deepseek-v3.2':          'DeepSeek V3.2',
}
SHORT_MC = {
    'llama-3.1-8b-instruct':  'Llama 3.1 8B',
    'mistral-nemo':           'Mistral Nemo',
    'gemma-4-26b-a4b-it':    'Gemma 4 26B',
    'gpt-4o-mini':            'GPT-4o mini',
    'claude-haiku-4.5':       'Claude Haiku',
    'gemini-3-flash-preview': 'Gemini 3 Flash',
    'deepseek-v3.2':          'DeepSeek V3.2',
}
OPEN   = MODELS[:3]
CLOSED = MODELS[3:]
VARIANTS = ['V1_Wh_Question','V2_Yes_No','V3_Declarative','V4_Imperative']
VSHORT   = {'V1_Wh_Question':'V1 Wh','V2_Yes_No':'V2 Yes/No',
            'V3_Declarative':'V3 Decl.','V4_Imperative':'V4 Imp.'}
METRICS  = ['bertscore','cosine','rouge_l','jaccard']
MLAB     = {'bertscore':'BERTScore','cosine':'Cosine',
            'rouge_l':'ROUGE-L','jaccard':'Jaccard'}
PAIRS = [
    'V1_Wh_Question_vs_V2_Yes_No',
    'V1_Wh_Question_vs_V3_Declarative',
    'V1_Wh_Question_vs_V4_Imperative',
    'V2_Yes_No_vs_V3_Declarative',
    'V2_Yes_No_vs_V4_Imperative',
    'V3_Declarative_vs_V4_Imperative',
]
PLAB = {
    'V1_Wh_Question_vs_V2_Yes_No'     : 'V1 vs V2 (Wh vs Yes/No)',
    'V1_Wh_Question_vs_V3_Declarative': 'V1 vs V3 (Wh vs Decl.)',
    'V1_Wh_Question_vs_V4_Imperative' : 'V1 vs V4 (Wh vs Imp.)',
    'V2_Yes_No_vs_V3_Declarative'     : 'V2 vs V3 (Yes/No vs Decl.)',
    'V2_Yes_No_vs_V4_Imperative'      : 'V2 vs V4 (Yes/No vs Imp.)',
    'V3_Declarative_vs_V4_Imperative' : 'V3 vs V4 (Decl. vs Imp.)',
}
MC_TASKS_ORDER = [
    'llama-3.1-8b-instruct','mistral-nemo','gemma-4-26b-a4b-it',
    'gpt-4o-mini','claude-haiku-4.5','gemini-3-flash-preview','deepseek-v3.2'
]

# -- 53 TASK LIST --------------------------------------------------------------
MC_TASKS = [
    ('task065','Commonsense Reasoning','aNLI'),
    ('task069','Commonsense Reasoning','aNLI'),
    ('task070','Commonsense Reasoning','aNLI'),
    ('task190','Commonsense Reasoning','HellaSwag'),
    ('task213','Text Completion, Narrative','ROCStories'),
    ('task214','Text Completion, Narrative','ROCStories'),
    ('task220','Commonsense Reasoning','PIQA'),
    ('task296','Question Answering','SQuAD'),
    ('task297','Question Answering','SQuAD'),
    ('task385','Commonsense Reasoning','WinoGrande'),
    ('task580','Social, Commonsense','SocialIQA'),
    ('task1297','Science, Question Answering','QASC'),
    ('task1387','Question Answering','MultiRC'),
    ('task1419','Mathematics','MathQA'),
    ('task1420','Mathematics','MathQA'),
    ('task1421','Mathematics','MathQA'),
    ('task1423','Mathematics','MathQA'),
    ('task1612','Question Answering','ARC'),
    ('task1678','Question Answering','ARC'),
]
CL_TASKS = [
    ('task050','Sentiment Analysis','MPQA'),
    ('task114','Toxic Language','Measuring Hate Speech'),
    ('task133','Stereotype Detection','StereoSet'),
    ('task155','Toxic Language','TweetEval'),
    ('task158','Toxic Language','TweetEval'),
    ('task161','Toxic Language','TweetEval'),
    ('task162','Toxic Language','TweetEval'),
    ('task163','Toxic Language','TweetEval'),
    ('task279','Text Similarity','PAWS'),
    ('task280','Text Similarity','PAWS'),
    ('task286','Toxic Language','Jigsaw'),
    ('task316','Natural Language Inference','SNLI'),
    ('task317','Natural Language Inference','SNLI'),
    ('task319','Natural Language Inference','SNLI'),
    ('task320','Natural Language Inference','SNLI'),
    ('task322','Natural Language Inference','SNLI'),
    ('task323','Natural Language Inference','SNLI'),
    ('task325','Natural Language Inference','SNLI'),
    ('task326','Natural Language Inference','SNLI'),
    ('task327','Natural Language Inference','SNLI'),
    ('task328','Natural Language Inference','SNLI'),
    ('task335','Toxic Language','Measuring Hate Speech'),
    ('task337','Toxic Language','Measuring Hate Speech'),
    ('task607','Coreference Resolution','WinoGrande'),
    ('task608','Coreference Resolution','WinoGrande'),
    ('task609','Coreference Resolution','WinoGrande'),
    ('task904','Stereotype Detection','StereoSet'),
    ('task905','Stereotype Detection','StereoSet'),
    ('task1186','Natural Language Inference','MSNLI'),
    ('task1283','Toxic Language','MultiHateCheck'),
    ('task1284','Toxic Language','MultiHateCheck'),
    ('task1347','Toxic Language','HateSpeech18'),
    ('task1502','Sentiment, Opinion','Amazon Reviews'),
    ('task1724','Toxic Language','HateXplain'),
]

# -- DATA LOADING --------------------------------------------------------------
def load_summary():
    d = {}
    with open(SUMMARY_CSV, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            d[(r['model'],r['type'],r['variant_or_pair'],r['metric'])] = \
                (float(r['avg']), float(r['ci95']))
    return d

def g(d, model, t, vop, metric):
    return d.get((model,t,vop,metric),(0.0,0.0))

def load_pvalues():
    rows = []
    with open(PVALUE_CSV, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r.get('p_raw') and r['significant'] not in ('INVALID',''):
                r['p_raw'] = float(r['p_raw'])
                rows.append(r)
    return rows

def load_conv(fname):
    with open(fname, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

# -- FORMAT HELPERS ------------------------------------------------------------
def sep(char='=',w=88): return char*w

def pval_fmt(p):
    if p < 0.001:
        exp=0; v=p
        while v<1.0 and exp<300: v*=10; exp+=1
        return str(round(v,2))+'e-'+str(exp)
    return str(round(p,3))

def col_widths(headers,rows):
    w=[len(h) for h in headers]
    for row in rows:
        for i,c in enumerate(row):
            w[i]=max(w[i],len(str(c)))
    return w

def print_table(headers,rows):
    w=col_widths(headers,rows)
    def fr(cells):
        return '| '+' | '.join(str(c).ljust(w[i]) for i,c in enumerate(cells))+' |'
    div='|-'+'-|-'.join('-'*x for x in w)+'-|'
    return '\n'.join([fr(headers),div]+[fr(r) for r in rows])

# -- ALL TABLE GENERATORS ------------------------------------------------------

def table_model_overview():
    h=['Model','Group','Architecture','Parameters']
    r=[
        ['Llama 3.1 8B',   'Open',    'Dense, GQA', '8B'],
        ['Mistral Nemo',   'Open',    'Dense, MHA', '12.2B'],
        ['Gemma 4 26B',    'Open',    'MoE',        '26B (3.8B active)'],
        ['GPT-4o mini',    'Closed',  '--',         '--'],
        ['Claude Haiku',   'Closed',  '--',         '--'],
        ['Gemini 3 Flash', 'Closed',  '--',         '--'],
        ['DeepSeek V3.2',  'Closed*', '--',         '--'],
    ]
    return print_table(h,r)+'\n* MIT-licensed weights; classified as closed by API access method.'

def table_730_breakdown():
    h=['Test Group','Tests','Breakdown']
    r=[
        ['Within-variant stability','168','6 framing pairs x 7 models x 4 metrics'],
        ['Open vs Closed',          '16', '4 metrics x 4 framings'],
        ['Cross-model stability',   '336','21 model pairs x 4 metrics x 4 framings'],
        ['Inter-variant similarity','210','6 framing pairs x 5 comparisons x 7 models'],
        ['TOTAL',                   '730',''],
    ]
    return print_table(h,r)

def table2_cosine_stability(d):
    h=['Model','V1 Wh','V2 Yes/No','V3 Decl.','V4 Imp.','Overall']
    rows=[]
    for m in MODELS:
        vals=[g(d,m,'stability',v,'cosine')[0] for v in VARIANTS]
        ov=round(sum(vals)/4,4)
        rows.append([SHORT[m]]+[str(round(v,4)) for v in vals]+[str(ov)])
    rows.sort(key=lambda x:float(x[-1]),reverse=True)
    return print_table(h,rows)

def table3_declarative_penalty(d):
    h=['Model','V3 Score','Next Lowest','Penalty']
    rows=[]
    for m in MODELS:
        v3=g(d,m,'stability','V3_Declarative','cosine')[0]
        others=[(g(d,m,'stability',v,'cosine')[0],
                 VSHORT[v]) for v in VARIANTS if v!='V3_Declarative']
        others.sort(key=lambda x:x[0])
        nv,nl=others[0]
        penalty=round(nv-v3,4)
        rows.append([SHORT[m],str(round(v3,4)),nl+': '+str(round(nv,4)),
                     ('+' if penalty>=0 else '')+str(penalty)])
    return print_table(h,rows)+\
        '\n+ Positive = V3 lower than next lowest = penalty exists\n'+\
        '  Mistral exception: V4 marginally lower than V3 (p=0.454, not significant)'

def table4_inter_variant_similarity(d):
    h=['Framing Pair']+[SHORT[m].split()[0] for m in MODELS]
    rows=[]
    for pair in PAIRS:
        row=[PLAB[pair]]
        for m in MODELS:
            row.append(str(round(g(d,m,'divergence',pair,'cosine')[0],4)))
        rows.append(row)
    return print_table(h,rows)+\
        '\nHigher = more similar outputs between those two framings\n'+\
        'Bold least similar pair per model, italic most similar pair per model'

def table5_framing_sensitivity(d):
    h=['Model','Min Inter-Variant Similarity','Least Similar Pair']
    rows=[]
    for m in MODELS:
        mv=999; mp=''
        for pair in PAIRS:
            v=g(d,m,'divergence',pair,'cosine')[0]
            if v<mv: mv=v; mp=PLAB[pair]
        rows.append([SHORT[m],str(round(mv,4)),mp])
    rows.sort(key=lambda x:float(x[1]))
    return print_table(h,rows)+\
        '\nLower = model outputs most different when framing switches'

def table6_open_vs_closed(d):
    h=['Group','Models','Avg Cosine Stability']
    om=round(sum(sum(g(d,m,'stability',v,'cosine')[0] for v in VARIANTS)/4
               for m in OPEN)/3,4)
    cm=round(sum(sum(g(d,m,'stability',v,'cosine')[0] for v in VARIANTS)/4
               for m in CLOSED)/4,4)
    gap=round(cm-om,4)
    pct=round((cm-om)/om*100,1)
    rows=[
        ['Open',  'Llama, Mistral, Gemma',                     str(om)],
        ['Closed','GPT-4o mini, Claude, Gemini, DeepSeek',     str(cm)],
        ['Gap',   '--',                                         '+'+str(gap)+' (+'+str(pct)+'%)'],
    ]
    return print_table(h,rows)+\
        '\nDescriptive result for these 7 models only. Not a general law.'

def table7_significance(pvals):
    h=['Test Group','Significant','Total','Rate']
    groups=[
        ('open_vs_closed','Open vs Closed'),
        ('within_variant_stability','Within-Variant Stability'),
        ('cross_model_stability','Cross-Model Stability'),
        ('divergence_pair','Inter-Variant Similarity'),
    ]
    rows=[]
    ts=0; ta=0
    for gk,gl in groups:
        gr=[r for r in pvals if r['test_group']==gk
            and r['significant'] not in ('INVALID','') and r.get('p_raw','')]
        sig=sum(1 for r in gr if r['significant']=='YES')
        tot=len(gr)
        rows.append([gl,str(sig),str(tot),str(round(sig/tot*100,1))+'%'])
        ts+=sig; ta+=tot
    rows.append(['TOTAL',str(ts),str(ta),str(round(ts/ta*100,1))+'%'])
    return print_table(h,rows)

def table8_mc_cl():
    h=['Measurement','MC Tasks (19)','CL Tasks (34)','Difference']
    rows=[
        ['Stability avg (cosine)',         '0.8554','0.7741','+0.0813'],
        ['Inter-variant similarity (cosine)','0.9102','0.8336','+0.0766'],
    ]
    return print_table(h,rows)+\
        '\nMC inflation = 9.2% -- 46.4% full answer convergence in MC tasks\n'+\
        'CL inter-variant similarity (0.8336) is the reliable framing sensitivity estimate'

def table9_convergence(mc_rows,cl_rows):
    h=['Model','MC Full Conv.','MC Rate','CL Full Conv.','CL Rate']
    rows=[]
    for mk in MC_TASKS_ORDER:
        label=SHORT_MC[mk]
        mc_sub=[r for r in mc_rows if r['model']==mk]
        cl_sub=[r for r in cl_rows if r['model']==mk]
        mfc=sum(1 for r in mc_sub if r['convergence_type']=='FULL_CONVERGENCE')
        cfc=sum(1 for r in cl_sub if r['convergence_type']=='FULL_CONVERGENCE')
        mt=max(len(mc_sub),1); ct=max(len(cl_sub),1)
        rows.append([label,
                     str(mfc)+'/'+str(mt),str(round(mfc/mt*100,1))+'%',
                     str(cfc)+'/'+str(ct),str(round(cfc/ct*100,1))+'%'])
    return print_table(h,rows)+\
        '\nFull convergence = all 4 framings produced the same answer'

def table_a1_bertscore(d):
    h=['Model','V1 Wh','V2 Yes/No','V3 Decl.','V4 Imp.','Overall']
    rows=[]
    for m in MODELS:
        vals=[g(d,m,'stability',v,'bertscore')[0] for v in VARIANTS]
        ov=round(sum(vals)/4,4)
        rows.append([SHORT[m]]+[str(round(v,4)) for v in vals]+[str(ov)])
    rows.sort(key=lambda x:float(x[-1]),reverse=True)
    return print_table(h,rows)+\
        '\nGPT-4o mini overall avg = 0.9347 (V4 value 0.9394 is NOT the average)'

def table_a2_rougel(d):
    h=['Model','V1 Wh','V2 Yes/No','V3 Decl.','V4 Imp.','Overall']
    rows=[]
    for m in MODELS:
        vals=[g(d,m,'stability',v,'rouge_l')[0] for v in VARIANTS]
        ov=round(sum(vals)/4,4)
        rows.append([SHORT[m]]+[str(round(v,4)) for v in vals]+[str(ov)])
    rows.sort(key=lambda x:float(x[-1]),reverse=True)
    return print_table(h,rows)+\
        '\nGPT-4o mini overall avg = 0.5603 (V4 value 0.5869 is NOT the average)'

def table_a3_jaccard(d):
    h=['Model','V1 Wh','V2 Yes/No','V3 Decl.','V4 Imp.','Overall']
    rows=[]
    for m in MODELS:
        vals=[g(d,m,'stability',v,'jaccard')[0] for v in VARIANTS]
        ov=round(sum(vals)/4,4)
        rows.append([SHORT[m]]+[str(round(v,4)) for v in vals]+[str(ov)])
    rows.sort(key=lambda x:float(x[-1]),reverse=True)
    return print_table(h,rows)+\
        '\nGPT-4o mini overall avg = 0.4673 (V4 value 0.4965 is NOT the average)'

def table_b1_v3_pvals(pvals):
    h=['Model','Comparison','p-value','Significant?']
    v3tests=[r for r in pvals
             if r['test_group']=='within_variant_stability'
             and r['metric']=='cosine'
             and 'V3_Declarative' in r['comparison']
             and r.get('p_raw','')]
    v3tests.sort(key=lambda x:x['p_raw'])
    rows=[]
    for r in v3tests:
        sig='NOT SIGNIFICANT' if r['significant']=='NO' else 'YES'
        rows.append([r['model'][:16],r['comparison'][:20],
                     pval_fmt(r['p_raw']),sig])
    return print_table(h,rows)+\
        '\n21 = 3 comparisons (V1vsV3, V2vsV3, V3vsV4) x 7 models\n'+\
        'Sole non-significant: Mistral V3 vs V4, p=0.454'

def table_b2_nonsig(pvals):
    h=['Test Group','Model','Comparison','Metric','p-value']
    nonsig=[r for r in pvals
            if r['significant']=='NO'
            and r['metric']=='cosine'
            and r.get('p_raw','')]
    nonsig.sort(key=lambda x:x['p_raw'],reverse=True)
    rows=[]
    for r in nonsig[:10]:
        rows.append([r['test_group'][:22],r['model'][:16],
                     r['comparison'][:25],r['metric'],
                     str(round(r['p_raw'],3))])
    return print_table(h,rows)

def table_c1_tasklist():
    lines=[]
    lines.append('MULTIPLE CHOICE TASKS (19)')
    h=['#','Task ID','Domain','Source Dataset']
    rows=[[str(i+1),t,d,s] for i,(t,d,s) in enumerate(MC_TASKS)]
    lines.append(print_table(h,rows))
    lines.append('')
    lines.append('CLASSIFICATION TASKS (34)')
    rows=[[str(i+1),t,d,s] for i,(t,d,s) in enumerate(CL_TASKS)]
    lines.append(print_table(h,rows))
    return '\n'.join(lines)

# -- MAIN ----------------------------------------------------------------------
def main():
    print('Loading data...')
    d       = load_summary()
    pvals   = load_pvalues()
    mc_rows = load_conv(MC_CSV)
    cl_rows = load_conv(CL_CSV)

    out=[]

    def section(title,content,note=None):
        out.append('')
        out.append(sep('='))
        out.append('  '+title)
        out.append(sep('='))
        out.append(content)
        if note:
            out.append(note)

    # -- MAIN PAPER TABLES -----------------------------------------------------
    out.append(sep('*'))
    out.append('  ALL TABLES AND APPENDIX')
    out.append('  Pragmatic Prompt Framing and Output Distribution Shifts in LLMs')
    out.append('  Ankan Podder -- Western University -- Dr. Umair Rehman')
    out.append(sep('*'))

    out.append('')
    out.append(sep('-'))
    out.append('  MAIN PAPER TABLES')
    out.append(sep('-'))

    section('TABLE 1: Model Overview (Section 3.2)',
            table_model_overview())

    section('TABLE 2 (Section 3.7): Breakdown of 730 Statistical Tests',
            table_730_breakdown())

    section('TABLE 3: Cosine Stability per Model per Framing -- avg, n=530 (Section 4.1.1)',
            table2_cosine_stability(d))

    section('TABLE 4: V3 Declarative Stability and Penalty -- Cosine (Section 4.1.2)',
            table3_declarative_penalty(d))

    section('TABLE 5: Inter-Variant Similarity Matrix -- Cosine (Section 4.2)',
            table4_inter_variant_similarity(d),
            'Higher = more similar outputs. Lower = framing change more altered outputs.')

    section('TABLE 6: Framing Sensitivity Ranking (Section 4.2.2)',
            table5_framing_sensitivity(d))

    section('TABLE 7: Open vs Closed Average Cosine Stability (Section 4.3)',
            table6_open_vs_closed(d))

    section('TABLE 8: Significance Summary by Test Group (Section 4.4)',
            table7_significance(pvals))

    section('TABLE 9: MC vs CL Inter-Variant Similarity and Stability (Section 4.5)',
            table8_mc_cl())

    section('TABLE 10: MC and CL Full Convergence Rate per Model (Section 4.5)',
            table9_convergence(mc_rows,cl_rows))

    # -- APPENDIX A ------------------------------------------------------------
    out.append('')
    out.append(sep('-'))
    out.append('  APPENDIX A: FULL METRIC STABILITY TABLES')
    out.append(sep('-'))

    section('TABLE A1: BERTScore F1 Stability per Model per Framing (avg, n=530)',
            table_a1_bertscore(d))

    section('TABLE A2: ROUGE-L F1 Stability per Model per Framing (avg, n=530)',
            table_a2_rougel(d))

    section('TABLE A3: Jaccard Similarity Stability per Model per Framing (avg, n=530)',
            table_a3_jaccard(d))

    # -- APPENDIX B ------------------------------------------------------------
    out.append('')
    out.append(sep('-'))
    out.append('  APPENDIX B: STATISTICAL TEST DETAILS')
    out.append(sep('-'))

    section('TABLE B1: V3 Declarative Pairwise Stability Tests -- Cosine, BH Corrected',
            table_b1_v3_pvals(pvals))

    section('TABLE B2: Notable Non-Significant Tests -- Cosine, BH Corrected',
            table_b2_nonsig(pvals))

    # -- APPENDIX C ------------------------------------------------------------
    out.append('')
    out.append(sep('-'))
    out.append('  APPENDIX C: 53-TASK LIST')
    out.append(sep('-'))

    section('TABLE C1: Full Task List -- 19 MC + 34 CL = 53 Total',
            table_c1_tasklist())

    # -- CRITICAL NUMBERS REFERENCE --------------------------------------------
    out.append('')
    out.append(sep('='))
    out.append('  CRITICAL NUMBERS REFERENCE (do not mix these up)')
    out.append(sep('='))
    out.append("""
  GPT-4o mini CORRECT OVERALL AVERAGES:
    BERTScore: 0.9347   ROUGE-L: 0.5603   Jaccard: 0.4673
    (V4-specific values 0.9394/0.5869/0.4965 are in Appendix A only)

  V3 Declarative lowest in 6 of 7 models (NOT all 7)
    Mistral EXCEPTION: V4 (0.7549) < V3 (0.7603), p=0.454 NOT SIGNIFICANT
    Gemini penalty: 0.0662 (largest)   DeepSeek: 0.0579 (second)
    Gemini V3=0.7892 is ABOVE DeepSeek V3=0.7284

  Open avg: 0.7653   Closed avg: 0.8317   Gap: +8.7%
    Descriptive for these 7 models only -- not a general law
    DeepSeek: MIT license but closed API
    Gemma (open) = GPT-4o mini (closed) = 0.8490

  Inter-variant similarity (NOT divergence):
    Higher = more similar outputs
    Lower  = framing change more altered outputs

  Table gap signs (Table 4):
    POSITIVE = V3 lower than next lowest = penalty EXISTS
    NEGATIVE = V3 higher (Mistral exception only)
""")

    output='\n'.join(out)
    with open(OUTPUT_TXT,'w',encoding='utf-8') as f:
        f.write(output)
    print(f'Done. Saved to: {OUTPUT_TXT}')
    print(f'Lines: {len(output.splitlines())}')

if __name__=='__main__':
    main()
