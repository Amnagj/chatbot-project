from flask import Flask, render_template, request, jsonify
import pickle
import os
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import pymongo
from bson import ObjectId

app = Flask(__name__)

# Configuration MongoDB
MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "chatbot_db"

class ChatbotManager:
    def __init__(self):
        """Initialise la connexion MongoDB et charge le modèle"""
        self.client = pymongo.MongoClient(MONGO_URI)
        self.db = self.client[DB_NAME]
        self.sentences_collection = self.db["sentences"]
        self.model_path = 'chatbot_model.pkl'
        self.chatbot = None
        self.load_model()
        
    def load_model(self):
        """Charge le modèle s'il existe"""
        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, 'rb') as f:
                    model_data = pickle.load(f)
                self.chatbot = {
                    'vectorizer': model_data['vectorizer'],
                    'questions': model_data['questions'],
                    'responses': model_data['responses']
                }
                print("✓ Chatbot chargé avec succès!")
            except Exception as e:
                print(f"⚠ Erreur lors du chargement: {e}")
                self.chatbot = None
        else:
            print("⚠ Modèle non trouvé. Utilisez l'interface admin pour entraîner.")
            self.chatbot = None
            
    def preprocess_text(self, text):
        """Nettoie le texte"""
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        return text
        
    def get_response(self, user_input):
        """Trouve la meilleure réponse"""
        if self.chatbot is None:
            return "Le chatbot n'est pas encore entraîné. Utilisez l'interface admin."
            
        processed_input = self.preprocess_text(user_input)
        input_vector = self.chatbot['vectorizer'].transform([processed_input])
        questions_vectors = self.chatbot['vectorizer'].transform(self.chatbot['questions'])
        similarities = cosine_similarity(input_vector, questions_vectors)[0]
        best_match_idx = similarities.argmax()
        best_similarity = similarities[best_match_idx]
        
        if best_similarity > 0.3:
            return self.chatbot['responses'][best_match_idx]
        else:
            return "Je ne suis pas sûr de comprendre. Pouvez-vous reformuler?"
            
    def add_knowledge(self, question, reponse):
        """Ajoute une connaissance à la base de données"""
        try:
            sentence_pair = {
                "question": question.lower().strip(),
                "reponse": reponse.strip()
            }
            self.sentences_collection.insert_one(sentence_pair)
            return True
        except Exception as e:
            print(f"Erreur lors de l'ajout: {e}")
            return False
            
    def get_all_knowledge(self):
        """Récupère toutes les connaissances"""
        items = []
        for item in self.sentences_collection.find():
            items.append({
                'id': str(item['_id']),
                'question': item['question'],
                'reponse': item['reponse']
            })
        return items
        
    def delete_knowledge(self, item_id):
        """Supprime une connaissance"""
        try:
            result = self.sentences_collection.delete_one({'_id': ObjectId(item_id)})
            return result.deleted_count > 0
        except Exception as e:
            print(f"Erreur lors de la suppression: {e}")
            return False
            
    def clear_all(self):
        """Supprime toutes les connaissances"""
        try:
            self.sentences_collection.delete_many({})
            return True
        except Exception as e:
            print(f"Erreur: {e}")
            return False
            
    def train_model(self):
        """Entraîne le modèle sur les données MongoDB"""
        try:
            all_data = list(self.sentences_collection.find())
            
            if len(all_data) == 0:
                return False, "Aucune donnée d'entraînement"
                
            questions = [self.preprocess_text(item['question']) for item in all_data]
            responses = [item['reponse'] for item in all_data]
            
            vectorizer = TfidfVectorizer()
            vectorizer.fit(questions)
            
            model_data = {
                'vectorizer': vectorizer,
                'questions': questions,
                'responses': responses
            }
            
            with open(self.model_path, 'wb') as f:
                pickle.dump(model_data, f)
                
            self.load_model()
            return True, f"Modèle entraîné avec {len(all_data)} entrées"
        except Exception as e:
            return False, str(e)

# Initialiser le gestionnaire
manager = ChatbotManager()

@app.route('/')
def home():
    """Page du chat"""
    return render_template('index.html')

@app.route('/admin')
def admin():
    """Page d'administration"""
    return render_template('admin.html')

@app.route('/chat', methods=['POST'])
def chat():
    """Endpoint pour le chat"""
    user_message = request.json.get('message', '')
    if not user_message:
        return jsonify({'response': 'Message vide reçu.'})
    
    response = manager.get_response(user_message)
    return jsonify({'response': response})

@app.route('/admin/data', methods=['GET'])
def get_admin_data():
    """Récupère toutes les données pour l'admin"""
    items = manager.get_all_knowledge()
    model_trained = manager.chatbot is not None
    return jsonify({
        'items': items,
        'total': len(items),
        'model_trained': model_trained
    })

@app.route('/admin/add', methods=['POST'])
def add_knowledge():
    """Ajoute une nouvelle connaissance"""
    data = request.json
    question = data.get('question', '').strip()
    reponse = data.get('reponse', '').strip()
    
    if not question or not reponse:
        return jsonify({'success': False, 'message': 'Question et réponse requises'})
    
    success = manager.add_knowledge(question, reponse)
    return jsonify({'success': success})

@app.route('/admin/delete', methods=['POST'])
def delete_knowledge():
    """Supprime une connaissance"""
    data = request.json
    item_id = data.get('id')
    
    if not item_id:
        return jsonify({'success': False})
    
    success = manager.delete_knowledge(item_id)
    return jsonify({'success': success})

@app.route('/admin/clear', methods=['POST'])
def clear_all():
    """Supprime toutes les connaissances"""
    success = manager.clear_all()
    if success and os.path.exists(manager.model_path):
        os.remove(manager.model_path)
        manager.chatbot = None
    return jsonify({'success': success})

@app.route('/admin/train', methods=['POST'])
def train_model():
    """Entraîne le modèle"""
    success, message = manager.train_model()
    return jsonify({'success': success, 'message': message})

if __name__ == '__main__':
    app.run(debug=True, port=5000)