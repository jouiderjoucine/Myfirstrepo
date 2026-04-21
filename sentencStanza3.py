import stanza
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

# 1. Initialize the AI Pipeline (Sentence segmentation only)
nlp = stanza.Pipeline('zh-hans', processors='tokenize', use_gpu=False)

def get_soup(url):
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        r = requests.get(url, headers=headers, timeout=10)
        r.encoding = r.apparent_encoding
        return BeautifulSoup(r.text, 'html.parser')
    except Exception:
        return None

def extract_from_page(url, target_set):
    soup = get_soup(url)
    if not soup: return set()
    
    # Clean noise (Navbars, footers, and scripts often contain 'broken' sentences)
    for e in soup(['script', 'style', 'nav', 'footer', 'em']): 
        e.decompose()
    
    found_sentences = set()
    # Target elements most likely to contain narrative news text
    for item in soup.find_all(['p', 'h1', 'h2', 'h3', 'li', 'a']):
        text = item.get_text().strip()
        if len(text) < 10: continue # Filter out tiny fragments
        
        # AI Sentence Segmentation
        doc = nlp(text)
        for sent in doc.sentences:
            s_text = " ".join(sent.text.split())
            if any(c in s_text for c in target_set):
                found_sentences.add(s_text)
    return found_sentences

# --- CONFIGURATION ---
base_url = "https://www.chinanews.com.cn/"
target_chars = "为 伟 伪 位 卫 危 味 唯 喂 围 委 威 巍 微 惟 慰 未 潍 炜 纬 维 葳 薇 谓 违 韦"
char_list = target_chars.split()
target_set = set(char_list)

# 2. DISCOVER "LIKE PAGES" (Internal Sections)
print(f"Searching for news sections on {base_url}...")
main_soup = get_soup(base_url)
links_to_scan = {base_url}

if main_soup:
    for a in main_soup.find_all('a', href=True):
        href = a['href']
        # Filter for major news categories: /gn/ (China), /gj/ (World), /cj/ (Finance), /sh/ (Society)
        if any(sec in href for sec in ['/gn/', '/gj/', '/cj/', '/sh/']):
            full_url = urljoin(base_url, href)
            if "chinanews.com.cn" in full_url:
                links_to_scan.add(full_url)

# 3. RUN MULTI-PAGE EXTRACTION
all_extracted = set()
# Limit to top 6 sections to balance speed and depth
for url in list(links_to_scan)[:20]:
    print(f"  > AI is analyzing: {url}")
    all_extracted.update(extract_from_page(url, target_set))

# 4. GROUP RESULTS BY CHARACTER
# We use a dictionary where each key is a character from your list
organized_data = {char: [] for char in char_list}

for sentence in all_extracted:
    for char in char_list:
        if char in sentence:
            organized_data[char].append(sentence)

# 5. DISPLAY RESULTS
print("\n" + "="*60)
print("SOCIOLINGUISTIC EXTRACTION: ORDERED BY CHARACTER")
print("="*60)

for char, sentences in organized_data.items():
    if sentences:
        # Deduplicate and sort by length for readability
        unique_list = sorted(list(set(sentences)), key=len)
        print(f"\n【 {char} 】 - Found {len(unique_list)} unique contexts:")
        for i, s in enumerate(unique_list[:12], 1): # Display up to 12 examples per character
            print(f"  {i}. {s}")
