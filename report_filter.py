"""Multilingual regex filter copied unchanged from knee-text-tfidf-logistic (cell 16).
It removes impression/conclusion lines and explicit diagnosis words so the text model
cannot just read the answer. In the project it runs after the Qwen2.5-3B scrub."""
import re

LEAK_RE = re.compile(
    r"(?i)("
    # EN injury / OA
    r"\btear(?:ing|s)?\b|\btorn\b|\brupture?s?\b|\bsprain\b|\bfractures?\b|"
    r"chondromalacia|osteoarthritis|"
    # ES / PT
    r"\broturas?\b|\brupturas?\b|\bdesgarro\b|\besguince\b|\bfracturas?\b|"
    r"condromalacia|\bartrosis\b|osteoartritis|"
    # TR (ASCII + dotted)
    r"y[iı]rt[iı][kğg]\w*|yirtil\w*|butunluk\s+kayb\w*|\bkopma\b|"
    r"kondromalazi|osteoartrit|\bk[iı]r[iı]k\b|"
    # NL
    r"[A-Za-z]*scheur\w*|\bgescheurd\b|ruptuur|fractuur|chondromalacie|\bartrose\b|"
    # HR / SR (Latin)
    r"puknuc\w*|\braskid\b|diskontinuitet|hondromalacij\w*|"
    # FR
    r"d[eé]chirure|desinsertion|rupture|\bentorse\b|chondromalacie|\barthrose\b|"
    # DE
    r"[A-Za-z]*riss\b|durchtrenn\w*|\bruptur\b|\bfraktur\b|\bbruch\b|chondromalazie|"
    # RU (Latinized as in prep miner)
    r"\brazryv\b|povrezhdeni\w*|"
    # EL native
    r"ρήξη|κάταγμα|χονδρομαλακία|οστεοαρθρίτιδα|"
    # section / hedge headers
    r"diagn[oó]stico|\bdiagnos[ei]\b|\btan[iı]\b|"
    r"\bimpression\b\s*:|impresi[oó]n\s*:|"
    r"\bconclus(?:ion|i[oó]n|ie|ão)?\b|beoordeling|sonu[cç]|συμπ[εέ]ρασμα|"
    r"compatible with|consistent with|in favor of|"
    r"compatible con|sugerente de|compat[ií]vel com|sugestivo de|"
    r"\buyumlu\b|\blehine\b|suggestief voor|verdacht auf|compatible avec|en faveur de|"
    r"acl\s+tear|pcl\s+tear|mcl\s+tear|meniscus\s+tear|meniscal\s+tear"
    r")"
)

POST_PATS = [
    # Mid-line impression/conclusion/diagnosis tails (not only start-of-line)
    re.compile(
        r"(?i)\b(?:"
        r"impression(?:s)?|impresi[oó]n(?:es)?|"
        r"conclusi[oó]n(?:es)?|conclus(?:ion|ie|ão)|"
        r"diagn[oó]stico|diagnose|diagnosis|"
        r"beoordeling|tan[iı]|sonu[cç]|συμπ[εέ]ρασμα"
        r")\s*:\s*.*"
    ),
    # Clinical question / indication lines that name the suspected tear
    re.compile(
        r"(?is)(?:^|\n)\s*(?:"
        r"indication|clinical\s+(?:history|information|inlichtingen)|"
        r"diagnostische\s+vraagstell(?:ing|ling)|antecedentes\s+cl[ií]nicos|"
        r"klinische\s+inlichtingen"
        r")\s*:.*?(?=\n\S|$)"
    ),
    # Impression / conclusion / diagnosis section headers (multilingual)
    re.compile(
        r"(?is)(?:^|\n)\s*(?:"
        r"impression(?:s)?|impresi[oó]n(?:es)?|"
        r"conclusi[oó]n(?:es)?|conclus(?:ion|ie|ão)|"
        r"diagn[oó]stico|diagnose|diagnosis|"
        r"beoordeling|opinion|tan[iı]|sonu[cç]|συμπ[εέ]ρασμα"
        r")\s*:.*?(?=\n\S|$)"
    ),
    # Injury conclusion phrases
    re.compile(
        r"(?i)\b(?:complete|partial|degenerate|degenerative|grade\s*[123i]+)?\s*"
        r"(?:"
        r"tear(?:ing|s)?|torn|rupture?s?|sprain|fractures?|"
        r"roturas?|rupturas?|desgarro|esguince|fracturas?|"
        r"y[iı]rt[iı][kğg]\w*|[A-Za-z]*scheur\w*|gescheurd|ruptuur|fractuur|"
        r"puknuc\w*|raskid|d[eé]chirure|entorse|"
        r"[A-Za-z]*riss\b|ruptur|fraktur|bruch|razryv|ρήξη|κάταγμα"
        r")\b[^.\n]{0,80}[.\n]?"
    ),
    # OA / chondromalacia
    re.compile(
        r"(?i)\b(?:"
        r"chondromalacia|condromalacia|kondromalazi|chondromalacie|chondromalazie|hondromalacij\w*|χονδρομαλακία|"
        r"osteoarthritis|osteoartritis|osteoartrit|artrosis|artrose|arthrose|οστεοαρθρίτιδα"
        r")\b[^.\n]{0,60}[.\n]?"
    ),
    # Ligament + injury
    re.compile(
        r"(?i)\b(?:ACL|PCL|MCL|LCL)\b[^.\n]{0,40}"
        r"(?:tear|rupture|sprain|injury|rotura|y[iı]rt|scheur|ρήξη)[^.\n]{0,40}[.\n]?"
    ),
    # Hedges
    re.compile(
        r"(?i)(?:"
        r"compatible with|consistent with|in favor of|"
        r"compatible con|sugerente de|compat[ií]vel com|sugestivo de|"
        r"uyumlu|lehine|suggestief voor|verdacht auf|compatible avec|en faveur de"
        r")[^.\n]{0,80}[.\n]?"
    ),
]


def post_filter(text):
    s = text or ""
    for p in POST_PATS:
        s = p.sub(" ", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()
