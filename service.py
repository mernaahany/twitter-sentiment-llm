from sentiment.chain import build_chain, make_content
from sentiment.prompts import Mode

def analyze(text: str, mode: Mode = "reliable"):
    chain = build_chain(mode)
    return chain.invoke({"content": make_content(text)})

