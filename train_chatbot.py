import pymongo
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import nltk
from nltk.corpus import stopwords
import re

# Télécharger les stopwords français
nltk.download('stopwords', quiet=True)

class ChatbotTrainer:
    def __init__(self, mongo_uri="mongodb://localhost:27017/", db_name="chatbot_db"):
        """Initialise la connexion MongoDB"""
        self.client = pymongo.MongoClient(mongo_uri)
        self.db = self.client[db_name]
        self.sentences_collection = self.db["sentences"]
        self.vectorizer = TfidfVectorizer()
        self.stop_words = set(stopwords.words('french'))
        
    def add_sentence_pair(self, question, reponse):
        """Ajoute une paire question-réponse dans MongoDB"""
        sentence_pair = {
            "question": question.lower().strip(),
            "reponse": reponse.strip()
        }
        self.sentences_collection.insert_one(sentence_pair)
        print(f"✓ Ajouté: Q: '{question}' -> R: '{reponse}'")
        
    def preprocess_text(self, text):
        """Nettoie le texte"""
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        return text
        
    def train(self):
        """Entraîne le modèle sur toutes les données MongoDB"""
        # Récupérer toutes les sentences
        all_data = list(self.sentences_collection.find())
        
        if len(all_data) == 0:
            print("⚠ Aucune donnée d'entraînement trouvée!")
            return False
            
        questions = [self.preprocess_text(item['question']) for item in all_data]
        responses = [item['reponse'] for item in all_data]
        
        # Vectorisation TF-IDF
        self.vectorizer.fit(questions)
        
        # Sauvegarder le modèle
        model_data = {
            'vectorizer': self.vectorizer,
            'questions': questions,
            'responses': responses
        }
        
        with open('chatbot_model.pkl', 'wb') as f:
            pickle.dump(model_data, f)
            
        print(f"✓ Modèle entraîné avec {len(all_data)} paires question-réponse")
        return True
        
    def view_all_data(self):
        """Affiche toutes les données d'entraînement"""
        all_data = list(self.sentences_collection.find())
        print(f"\n=== Base de données ({len(all_data)} entrées) ===")
        for i, item in enumerate(all_data, 1):
            print(f"{i}. Q: {item['question']}")
            print(f"   R: {item['reponse']}\n")
            
    def clear_database(self):
        """Vide toute la base de données"""
        self.sentences_collection.delete_many({})
        print("✓ Base de données vidée")


def mode_entrainement():
    """Mode interactif pour entrer des données d'entraînement"""
    trainer = ChatbotTrainer()
    
    print("\n=== MODE ENTRAÎNEMENT DU CHATBOT ===")
    print("Commandes disponibles:")
    print("  - Entrez une question et une réponse")
    print("  - 'voir' : afficher toutes les données")
    print("  - 'vider' : vider la base de données")
    print("  - 'train' : entraîner le modèle")
    print("  - 'quit' : quitter\n")
    
    while True:
        question = input("Question (ou commande): ").strip()
        
        if question.lower() == 'quit':
            break
        elif question.lower() == 'voir':
            trainer.view_all_data()
            continue
        elif question.lower() == 'vider':
            confirm = input("Êtes-vous sûr de vouloir vider la BD? (oui/non): ")
            if confirm.lower() == 'oui':
                trainer.clear_database()
            continue
        elif question.lower() == 'train':
            trainer.train()
            continue
        elif not question:
            continue
            
        reponse = input("Réponse: ").strip()
        if reponse:
            trainer.add_sentence_pair(question, reponse)
        else:
            print("⚠ Réponse vide, ignorée.")


if __name__ == "__main__":
    # Exemples de données initiales
    trainer = ChatbotTrainer()
    
    # Ajouter quelques exemples par défaut
    exemples = [
        ("bonjour", "Bonjour! Comment puis-je vous aider?"),
        ("salut", "Salut! Comment ça va?"),
        ("comment tu t'appelles", "Je suis un chatbot créé pour vous aider."),
        ("au revoir", "Au revoir! À bientôt!"),
        ("merci", "De rien! C'est un plaisir de vous aider."),
    ]
    
    print("Ajout d'exemples par défaut...")
    for q, r in exemples:
        trainer.add_sentence_pair(q, r)
    
    # Lancer le mode interactif
    mode_entrainement()