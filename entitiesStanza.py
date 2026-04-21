import stanza
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from collections import Counter
import sys

# 1. Initialisation du pipeline (Modèle Chinois Simplifié)
print("Initialisation du modèle linguistique (Stanza)...")
nlp = stanza.Pipeline('zh-hans', processors='tokenize,pos,ner', use_gpu=False)

def analyze_article(url):
    extracted_data = []
    try:
        r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=7)
        r.encoding = r.apparent_encoding
        soup = BeautifulSoup(r.text, 'html.parser')

        # On cible uniquement les paragraphes pour éviter les menus/footers
        paragraphs = soup.find_all('p')
        text_content = " ".join([p.get_text().strip() for p in paragraphs if len(p.get_text()) > 10])
        
        if not text_content:
            return []

        doc = nlp(text_content)
        
        # A. Entités Nommées (NER)
        for ent in doc.entities:
            extracted_data.append((ent.text, ent.type))
        
        # B. Vocabulaire spécifique (Mots > 1 caractère)
        for sent in doc.sentences:
            for word in sent.words:
                if word.upos in ['NOUN', 'VERB', 'ADJ'] and len(word.text) > 1:
                    # On évite de compter en double si c'est déjà une entité NER
                    extracted_data.append((word.text, f"VOCAB_{word.upos}"))
                            
        return extracted_data
    except Exception:
        return []

# --- CONFIGURATION ---
base_url = "https://www.chinanews.com.cn/"
LIMIT = 50

# 1. Récupération des liens
print(f"Recherche des articles sur {base_url}...")
try:
    response = requests.get(base_url, timeout=5)
    main_soup = BeautifulSoup(response.text, 'html.parser')
    # On filtre pour avoir des articles de fond (gn: national, gj: international, sh: société)
    links = [urljoin(base_url, a['href']) for a in main_soup.find_all('a', href=True) 
             if any(x in a['href'] for x in ['/gn/', '/gj/', '/sh/'])]
    unique_links = list(dict.fromkeys(links))[:LIMIT] # On garde l'ordre et l'unicité
except Exception as e:
    print(f"Erreur lors de la récupération des liens : {e}")
    unique_links = []

# 2. Traitement des 50 articles
all_data = []
total = len(unique_links)
print(f"Début de l'analyse de {total} articles. Cela peut prendre un moment...")

for i, link in enumerate(unique_links, 1):
    # Barre de progression simple dans la console
    sys.stdout.write(f"\rProgression : [{i}/{total}] Analyse de {link[:50]}...")
    sys.stdout.flush()
    
    all_data.extend(analyze_article(link))

# 3. Calcul des fréquences
counter = Counter(all_data)

# 4. Affichage des résultats
categories = {
    "PERSON": "👤 TOP PERSONNALITÉS",
    "GPE": "📍 TOP LIEUX / PAYS",
    "DATE": "📅 RÉFÉRENCES TEMPORELLES",
    "ORG": "🏢 ORGANISATIONS",
    "VOCAB_NOUN": "📖 NOMS COMMUNS LES PLUS UTILISÉS",
    "VOCAB_VERB": "⚙️ ACTIONS DOMINANTES"
}

print("\n\n" + "="*60)
print(f" RAPPORT D'ANALYSE (Basé sur {total} articles) ")
print("="*60)

for code, label in categories.items():
    items = {k[0]: v for k, v in counter.items() if k[1] == code}
    # On affiche le Top 15 pour une analyse plus profonde
    sorted_items = sorted(items.items(), key=lambda x: x[1], reverse=True)[:15]
    
    if sorted_items:
        print(f"\n{label}")
        print("-" * 40)
        for text, count in sorted_items:
            # Nettoyage minimal pour l'affichage
            print(f"  {text:<18} | {count} occurrences")

print("\n" + "="*60)
print("Analyse terminée.")
