import stanza
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from collections import Counter

# 1. Initialisation pour le Chinois Simplifié
# 'tokenize' suffit pour identifier les mots, 'pos' aide à filtrer la ponctuation
nlp = stanza.Pipeline('zh-hans', processors='tokenize,pos', use_gpu=False)

def get_chinese_word_list(url, target_set):
    words_in_url = []
    try:
        r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=5)
        r.encoding = r.apparent_encoding
        soup = BeautifulSoup(r.text, 'html.parser')

        # Extraction du texte
        texts = [tag.get_text().strip() for tag in soup.find_all(['p', 'h1', 'h2'])]
        
        for text in texts:
            if not text: continue
            doc = nlp(text)
            for sent in doc.sentences:
                for word in sent.words:
                    # On vérifie si le caractère cible est présent dans le mot segmenté
                    if any(char in word.text for char in target_set):
                        if word.upos != 'PUNCT' and len(word.text) < 5:
                            words_in_url.append(word.text)
        return words_in_url
    except Exception:
        return []

# --- CONFIGURATION ---
base_url = "https://www.chinanews.com.cn/"
target_chars = "亮 彰 昭 晃 朗"
char_list = target_chars.split()
target_set = set(char_list)

# 1. Récupération des liens
try:
    response = requests.get(base_url, timeout=5)
    main_soup = BeautifulSoup(response.text, 'html.parser')
    links = [urljoin(base_url, a['href']) for a in main_soup.find_all('a', href=True) 
             if any(x in a['href'] for x in ['/gn/', '/gj/', '/sh/'])]
    links = list(set(links))[:15]  # On limite à 15 articles pour le test
except:
    links = []

# 2. Collecte de tous les mots trouvés (avec doublons pour compter)
all_extracted_words = []
for link in links:
    print(f"Analyse en cours : {link}")
    all_extracted_words.extend(get_chinese_word_list(link, target_set))

# 3. Comptage des fréquences
word_counts = Counter(all_extracted_words)

# 4. Organisation par caractère et Affichage
print("\n" + "="*40)
print(f"{'MOT':<15} | {'FRÉQUENCE':<10}")
print("-" * 40)

# On regroupe les résultats pour l'affichage
for char in char_list:
    # Filtrer les mots du compteur qui contiennent le caractère spécifique
    relevant_words = {word: count for word, count in word_counts.items() if char in word}
    
    if relevant_words:
        print(f"\n【 Caractère : {char} 】")
        # Tri par fréquence décroissante
        sorted_words = sorted(relevant_words.items(), key=lambda x: x[1], reverse=True)
        for word, count in sorted_words:
            print(f"  {word:<12} | {count}")
    else:
        print(f"\n【 {char} 】: Aucun mot trouvé.")

print("\n" + "="*40)
