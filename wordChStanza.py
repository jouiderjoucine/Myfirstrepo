import stanza
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

# 1. Initialisation pour le Chinois Simplifié
# On utilise uniquement 'tokenize' et 'pos' pour la rapidité
nlp = stanza.Pipeline('zh-hans', processors='tokenize,pos', use_gpu=False)

def get_chinese_words(url, target_set):
    try:
        r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=5)
        r.encoding = 'utf-8' # Forcer l'encodage pour le chinois
        soup = BeautifulSoup(r.text, 'html.parser')

        # Extraction des zones de texte riches en contenu
        texts = [tag.get_text().strip() for tag in soup.find_all(['p', 'h1', 'h2'])]
        found_words = set()

        for text in texts:
            if not text: continue
            doc = nlp(text)
            for sent in doc.sentences:
                for word in sent.words:
                    # Vérifie si le mot contient un de nos caractères "Akira"
                    if any(char in word.text for char in target_set):
                        # On élimine la ponctuation et les mots trop longs (erreurs de segmentation)
                        if word.upos != 'PUNCT' and len(word.text) < 5:
                            found_words.add(word.text)
        return found_words
    except Exception as e:
        return set()

# --- CONFIGURATION ---
base_url = "https://www.chinanews.com.cn/"
# Les caractères que vous étudiez
target_chars = "亮 彰 昭 晃 朗"
char_list = target_chars.split()
target_set = set(char_list)

# 1. Récupérer les liens d'actualité
try:
    response = requests.get(base_url, timeout=5)
    main_soup = BeautifulSoup(response.text, 'html.parser')
    # On cible les liens typiques de news (souvent contenant l'année ou /gn/ /gj/)
    links = [urljoin(base_url, a['href']) for a in main_soup.find_all('a', href=True) 
             if any(x in a['href'] for x in ['/gn/', '/gj/', '/sh/'])]
except:
    links = []

# 2. Analyse des articles (limité aux 15 premiers pour l'efficacité)
all_words = set()
for link in list(set(links))[:50]:
    print(f"Extraction sur : {link}")
    all_words.update(get_chinese_words(link, target_set))

# 3. Organisation par caractère
organized = {char: [] for char in char_list}
for word in all_words:
    for char in char_list:
        if char in word:
            organized[char].append(word)

print("\n" + "="*30)
print("VOCABULAIRE CHINOIS TROUVÉ")
print("="*30)

for char, words in organized.items():
    if words:
        # Tri alphabétique (pinyin)
        print(f"\n【 {char} 】: {', '.join(sorted(list(set(words))))}")
    else:
        print(f"\n【 {char} 】: Aucun mot trouvé.")
