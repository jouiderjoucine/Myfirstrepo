import stanza
import requests
from bs4 import BeautifulSoup

# 1. Initialize AI with Dependency Parsing (to find verbs and subjects)
# This is more "intelligent" as it understands the grammatical structure
nlp = stanza.Pipeline('zh-hans', processors='tokenize,pos,lemma,depparse', use_gpu=False)

def extract_clauses_ai(url, target_chars):
    headers = {'User-Agent': 'Mozilla/5.0'}
    r = requests.get(url, headers=headers)
    r.encoding = r.apparent_encoding
    soup = BeautifulSoup(r.text, 'html.parser')
    
    # Target news paragraphs
    text_blocks = [p.get_text().strip() for p in soup.find_all(['p', 'h1'])]
    target_set = set(target_chars.split())
    all_clauses = set()

    for block in text_blocks:
        if len(block) < 10: continue
        
        doc = nlp(block)
        for sent in doc.sentences:
            # We look for 'root' verbs or 'conj' (conjunctions) that start new clauses
            # A clause typically revolves around a verb (VERB)
            current_clause = []
            
            for word in sent.words:
                current_clause.append(word.text)
                
                # If we hit a comma, a conjunction, or a clause-ending particle
                # we treat the accumulated words as a potential 'Clause'
                if word.upos in ['PUNCT', 'CCONJ'] or word.deprel == 'conj':
                    clause_str = "".join(current_clause).strip("，。！？ ")
                    
                    # Check if this clause contains our target characters
                    if any(c in clause_str for c in target_set) and len(clause_str) > 3:
                        all_clauses.add(clause_str)
                    
                    current_clause = [] # Reset for next clause
                    
    return all_clauses

# --- Run ---
chars = "为 伟 伪 位 卫 危 味 唯 喂 围 委 威 巍 微 惟 慰 未 潍 炜 纬 维 葳 薇 谓 违 韦"
url = "https://www.chinanews.com.cn/"
results = extract_clauses_ai(url, chars)

print(f"Found {len(results)} Clauses:")
for i, clause in enumerate(list(results)[:20], 1):
    print(f"{i}. {clause}")
