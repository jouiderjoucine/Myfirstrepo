import stanza
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

# Initialisation : 'ja' pour le japonais ou 'zh-hans' pour le chinois
# Pour Akira et vos caractères, le modèle 'ja' (japonais) est recommandé
nlp = stanza.Pipeline('ja', processors='tokenize,pos', use_gpu=False)

def get_words_from_url(url, target_set):
    try:
        r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=5)
        r.encoding = r.apparent_encoding
        soup = BeautifulSoup(r.text, 'html.parser')

        # Extraction du texte des paragraphes et titres
        texts = [p.get_text().strip() for p in soup.find_all(['p', 'h1', 'h2', 'h3'])]
        found_words = set()

        for text in texts:
            if len(text) < 2: continue
            doc = nlp(text)
            for sent in doc.sentences:
                for word in sent.words:
                    # On vérifie si l'un de nos caractères cibles est DANS le mot trouvé
                    if any(char in word.text for char in target_set):
                        # On ne garde que les mots (on ignore la ponctuation seule)
                        if word.upos != 'PUNCT':
                            found_words.add(word.text)
        return found_words
    except Exception as e:
        print(f"Erreur sur {url}: {e}")
        return set()

# --- CONFIG ---
# Utilisons une source japonaise puisque nous parlons de "Akira"
base_url = "https://www.asahi.com/" 
# Vos caractères "Akira"
target_chars = "亮 彰 昭 晃 朗"
char_list = target_chars.split()
target_set = set(char_list)

# 1. Récupération des liens (logique simplifiée pour l'exemple)
try:
    main_page = requests.get(base_url, timeout=5).text
    main_soup = BeautifulSoup(main_page, 'html.parser')
    # On cherche des articles (balises <a> avec des liens vers des news)
    links = [urljoin(base_url, a['href']) for a in main_soup.find_all('a', href=True) if len(a['href']) > 10]
except:
    links = []

# 2. Extraction des mots
all_found_words = set()
for link in list(set(links))[:50]: # On scanne les 10 premiers liens uniques
    print(f"Analyse des mots dans : {link}")
    all_found_words.update(get_words_from_url(link, target_set))

# 3. Organisation et Affichage
organized = {char: [] for char in char_list}
for word in all_found_words:
    for char in char_list:
        if char in word:
            organized[char].append(word)

print("\n--- RÉSULTATS PAR MOT (VOCABULAIRE) ---")
for char, words in organized.items():
    if words:
        # On trie par longueur pour avoir les mots les plus intéressants en premier
        clean_words = sorted(list(set(words)), key=len)
        print(f"\n【 {char} 】: {', '.join(clean_words)}")
    else:
        print(f"\n【 {char} 】: Aucun mot trouvé dans les articles récents.")
