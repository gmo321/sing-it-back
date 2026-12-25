"""Project-wide constants (frozen; planning/01_architecture.md section 5)."""

SEED = 13
PAUSE_MIN_REST = 1.0
MAX_NEW_TOKENS = 48
SYSTEMS = ("plain", "decoding", "training", "both", "notes", "prompted", "gold")
ADAPTERS = ("plain", "training", "notes")
SYSTEM_TO_ADAPTER = {"plain": "plain", "decoding": "plain", "training": "training", "both": "training", "notes": "notes"}
SYSTEM_TO_PROMPT = {"plain": "plain", "decoding": "plain", "training": "spec", "both": "spec", "notes": "notes"}
SYSTEM_CONSTRAINED = {"plain": False, "decoding": True, "training": False, "both": True, "notes": False}
BASE_MODEL = "Qwen/Qwen3-0.6B-Base"
LLM_MODEL = "Qwen/Qwen3-8B"
PPL_MODEL = "openai-community/gpt2-large"
TINY_MODEL = "hf-internal-testing/tiny-random-gpt2"      # CPU tests only
YU_REPO_URL = "https://github.com/yy1lab/Lyrics-Conditioned-Neural-Melody-Generation"
YU_COMMIT = "7971979181bb93c0da7d82cf5e9885a0982bf298"
CMUDICT_URL = "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict"
CMUDICT_SHA256 = "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22"
FILLERS = frozenset("la na da oh ooh ah yeah hey whoa woah uh mm hmm doo dum di ba sha".split())
STOPWORDS = frozenset("""
a an the i me my mine we us our you your he him his she her it its they them their
this that these those who what which
am is are was were be been being have has had do does did
will would shall should can could may might must
and but or nor if so as than then because while
of at by for with to from in on off out up down over under into onto about through
not no too very just there here when where how why
i'm you're he's she's it's we're they're i've you've we've they've
i'll you'll he'll she'll we'll they'll i'd you'd he'd she'd we'd they'd
don't doesn't didn't can't won't isn't aren't wasn't weren't couldn't wouldn't shouldn't ain't
that's there's what's let's 'cause 'til 'em
""".split())
