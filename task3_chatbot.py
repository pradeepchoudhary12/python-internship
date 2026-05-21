"""
================================================================================
*** NLP AI CHATBOT WITH TF-IDF AND COSINE SIMILARITY MATCHING ***
================================================================================
File: Task3_Chatbot/task3_chatbot.py
Author: Antigravity AI Assistant
Role: Python Internship Project

This is a complete, professional, and educational AI chatbot script written for 
Python beginners. It implements fundamental Natural Language Processing (NLP) 
concepts from scratch using the NLTK library for preprocessing and scikit-learn 
for TF-IDF modeling.

No external corporate branding is included. All rights belong to the developer.
================================================================================
"""

import sys
import time
import random
import string
from datetime import datetime

# Configure stdout and stdin to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stdin.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Import terminal styling library
import colorama
from colorama import Fore, Style

# Import Natural Language Processing libraries
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Import mathematical matching libraries
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Initialize colorama to auto-reset colors back to normal after printing
colorama.init(autoreset=True)


class AIChatbot:
    """
    Main Chatbot class containing the NLP pipeline, predefined knowledge base,
    TF-IDF model, and intent-matching engine.
    """
    
    def __init__(self):
        # 1. Download necessary NLTK data automatically on startup
        self.download_resources()
        
        # 2. Initialize the Lemmatizer (to reduce words to their base forms)
        self.lemmatizer = WordNetLemmatizer()
        
        # 3. Create our Knowledge Base (Corpus of Intents, Questions, and Responses)
        self.corpus = [
            {
                "intent": "greetings",
                "questions": [
                    "hello", "hi", "hey", "good morning", "good afternoon", 
                    "is anyone there", "greetings", "hello chatbot", "hi there", 
                    "hey there", "what's up", "yo", "howdy"
                ],
                "responses": [
                    "Hello! I am your AI Chatbot. How can I help you today?",
                    "Hi there! How can I assist you?",
                    "Hey! Nice to meet you. What's on your mind?",
                    "Greetings! I'm here to chat with you. Ask me anything!"
                ]
            },
            {
                "intent": "farewell",
                "questions": [
                    "bye", "goodbye", "see you later", "exit", "quit", 
                    "talk to you later", "i am leaving", "have a good day", 
                    "bye bye", "adios", "farewell"
                ],
                "responses": [
                    "Goodbye! Have a wonderful day!",
                    "Bye! Take care and see you soon!",
                    "Farewell! Feel free to chat again anytime.",
                    "Goodbye! It was nice chatting with you!"
                ]
            },
            {
                "intent": "weather",
                "questions": [
                    "what is the weather like", "how is the weather today", 
                    "is it raining", "weather update", "what is the temperature today", 
                    "tell me the weather", "is it sunny", "is it cold outside", 
                    "weather forecast", "how is the temperature"
                ],
                "handler": self.get_weather_response
            },
            {
                "intent": "time_date",
                "questions": [
                    "what time is it", "what is the current time", "tell me the time", 
                    "what is today's date", "tell me the date", "what is the day today",
                    "what is the current date and time", "show me the time", 
                    "current date", "tell me the current day"
                ],
                "handler": self.get_time_date_response
            },
            {
                "intent": "general_knowledge",
                "questions": [
                    "what is the capital of France",
                    "what is the capital of India",
                    "what is the capital of USA",
                    "who wrote Romeo and Juliet",
                    "what is the largest planet in our solar system",
                    "what is the speed of light",
                    "what is the tallest mountain in the world",
                    "who is the father of computers",
                    "how many continents are there",
                    "which element has the chemical symbol O"
                ],
                "responses_mapping": {
                    "what is the capital of France": "The capital of France is Paris.",
                    "what is the capital of India": "The capital of India is New Delhi.",
                    "what is the capital of USA": "The capital of the United States is Washington, D.C.",
                    "who wrote Romeo and Juliet": "Romeo and Juliet was written by the famous English playwright William Shakespeare.",
                    "what is the largest planet in our solar system": "Jupiter is the largest planet in our solar system.",
                    "what is the speed of light": "The speed of light is approximately 299,792 kilometers per second (about 186,282 miles per second) in a vacuum.",
                    "what is the tallest mountain in the world": "Mount Everest is the tallest mountain in the world, standing at 8,848.86 meters (29,031.7 feet) above sea level.",
                    "who is the father of computers": "Charles Babbage is widely considered the father of the computer for inventing the Analytical Engine.",
                    "how many continents are there": "There are 7 continents on Earth: Asia, Africa, North America, South America, Antarctica, Europe, and Australia.",
                    "which element has the chemical symbol O": "The chemical symbol 'O' stands for Oxygen, which is crucial for most life on Earth."
                }
            }
        ]
        
        # Flattened structures to store questions and map them to their specific metadata
        self.flat_questions = []
        self.question_metadata = [] 
        
        # Construct flat lists for fast vector calculations
        self.build_flat_corpus()
        
        # 4. Initialize and Fit the TF-IDF Vectorizer
        # We supply our custom preprocessing function so that scikit-learn uses our NLTK lemmatized tokens
        self.vectorizer = TfidfVectorizer(
            tokenizer=self.preprocess_text, 
            lowercase=False, 
            token_pattern=None
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.flat_questions)

    def download_resources(self):
        """
        === NLP Concept: Corpus Resources ===
        Automatically downloads the NLTK resources required for the NLP pipeline.
        - 'punkt' & 'punkt_tab': Tokenization data used to segment paragraphs into sentences and sentences into words.
        - 'wordnet': A large lexical database of English words, providing semantic relations and dictionary structures.
        - 'omw-1.4': Open Multilingual WordNet database for extended mapping.
        """
        print(f"{Fore.BLUE}[System]{Style.RESET_ALL} Loading NLP resources. Please wait...")
        resources = ['punkt', 'punkt_tab', 'wordnet', 'omw-1.4']
        for res in resources:
            try:
                nltk.download(res, quiet=True)
            except Exception as e:
                print(f"{Fore.RED}[Warning]{Style.RESET_ALL} Could not download {res}: {e}")
        print(f"{Fore.GREEN}[System]{Style.RESET_ALL} NLP resources loaded successfully.\n")

    def preprocess_text(self, text):
        """
        === NLP Concept: Text Preprocessing ===
        Preprocesses a raw text string into a clean list of base word tokens.
        
        Step 1: Case Folding (Lowercasing)
        - Normalizes text by converting all characters to lowercase, ensuring "Hello" and "hello" match.
        
        Step 2: Punctuation Removal
        - Strips standard punctuation marks (like ?, !, ., ,) that don't add semantic weight for simple queries.
        
        Step 3: Tokenization
        - Uses `nltk.word_tokenize` to split the text string into individual word tokens (items in a list).
        
        Step 4: Lemmatization
        - Uses `nltk.stem.WordNetLemmatizer` to reduce each word to its dictionary base form (lemma).
          Unlike stemming (which chops off suffixes like 's' or 'ing' blindly), lemmatization relies on WordNet 
          vocabulary lookup to accurately convert words (e.g., 'leaves' -> 'leaf', 'running' -> 'run').
          
        Step 5: Stopwords Filtering (Added for High Matching Accuracy)
        - Removes highly frequent words (e.g., 'i', 'do', 'a', 'the', 'is') that do not carry unique 
          semantic information. This prevents unrelated questions from matching intents simply because 
          they share common functional words.
        """
        # Step 1: Case Folding (Lowercasing)
        text = text.lower()
        
        # Step 2: Punctuation Removal
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Step 3: Tokenization
        tokens = word_tokenize(text)
        
        # Step 4: Lemmatization
        lemmatized_tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        
        # Step 5: Stopword Filtering
        stopwords = {
            "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
            "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", 
            "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves", 
            "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", 
            "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if", "or", 
            "because", "as", "until", "while", "of", "at", "by", "for", "with", "about", 
            "against", "between", "into", "through", "during", "before", "after", "above", 
            "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", 
            "again", "further", "then", "once", "here", "there", "all", "any", "both", "each",
            "few", "more", "most", "other", "some", "such", "own", "so", "than", "too", "very",
            "s", "t", "can", "will", "just", "don", "should", "now",
            "what", "how", "who", "whom", "where", "when", "why", "which", "tell", "show",
            "get", "give", "like", "today", "current", "system", "please", "anyone"
        }
        
        filtered_tokens = [token for token in lemmatized_tokens if token not in stopwords]
        
        # Fallback: if all words in a query are stopwords (e.g. "what is that"), keep all lemmatized tokens 
        # to avoid empty vectors.
        if not filtered_tokens:
            return lemmatized_tokens
            
        return filtered_tokens

    def build_flat_corpus(self):
        """
        Flattens the structured corpus so we can train a single TF-IDF matrix.
        """
        for item in self.corpus:
            for question in item["questions"]:
                self.flat_questions.append(question)
                self.question_metadata.append(item)

    # Dynamic Intent Response Handlers
    def get_weather_response(self):
        """
        Simulates dynamic weather reporting without external API calls.
        """
        weather_reports = [
            "The weather is currently sunny and warm at 28°C with a gentle breeze.",
            "It is currently a bit cloudy and 22°C with a comfortable humidity level.",
            "It's raining lightly with a temperature of 18°C. A perfect day to stay indoors and chat!",
            "We are experiencing clear blue skies and a pleasant temperature of 25°C."
        ]
        return f"{Fore.YELLOW}{random.choice(weather_reports)}{Style.RESET_ALL}"

    def get_time_date_response(self):
        """
        Uses Python's datetime library to compute actual, current time/date values.
        """
        now = datetime.now()
        current_time = now.strftime("%I:%M %p")
        current_date = now.strftime("%A, %B %d, %Y")
        return (
            f"Today is {Fore.CYAN}{current_date}{Style.RESET_ALL} "
            f"and the current local time is {Fore.CYAN}{current_time}{Style.RESET_ALL}."
        )

    def get_response(self, user_query):
        """
        === NLP Concept: TF-IDF and Cosine Similarity Matching ===
        Processes the user's input query and maps it to the closest intent or question.
        
        Step 1: TF-IDF Vectorization
        - TF-IDF (Term Frequency-Inverse Document Frequency) quantifies word importance in a document list.
        - We transform the preprocessed user query into its numerical vector representation based on the vocabulary 
          learned during corpus fitting.
          
        Step 2: Cosine Similarity
        - Measures the angle between the user's query vector and all training questions' vectors in multi-dimensional space.
        - Score ranges from 0.0 (no similarity) to 1.0 (perfect identical match).
        
        Step 3: Intent Selection and Threshold Verification
        - We locate the index of the highest similarity score.
        - If the highest score is below a threshold (e.g., 0.25), the query is considered too distant,
          and a fallback "unrecognized query" response is selected.
        """
        # Step 1: Transform user query to TF-IDF vector
        user_tfidf = self.vectorizer.transform([user_query])
        
        # Step 2: Compute cosine similarity against all trained corpus questions
        similarities = cosine_similarity(user_tfidf, self.tfidf_matrix)[0]
        
        # Step 3: Find index of the best matching query
        best_match_idx = similarities.argmax()
        highest_similarity = similarities[best_match_idx]
        
        # Handle low similarity scores (fallback/unknown input)
        if highest_similarity < 0.25:
            fallback_responses = [
                "I'm sorry, I didn't quite catch that. Could you please rephrase your question?",
                "Hmm, I don't have that information in my database yet. You can ask me about greetings, the weather, current date/time, or basic general knowledge!",
                "I'm still learning! Could you try asking me something else? I can tell you about weather, time, or capital cities.",
                "I'm not sure how to answer that. Try asking something like: 'What is the capital of France?' or 'What is the current time?'"
            ]
            return random.choice(fallback_responses), "fallback", highest_similarity
        
        # Retrieve matched intent metadata
        matched_intent = self.question_metadata[best_match_idx]
        intent_name = matched_intent["intent"]
        
        # Process and route matched intent
        if intent_name == "greetings":
            return random.choice(matched_intent["responses"]), intent_name, highest_similarity
            
        elif intent_name == "farewell":
            return random.choice(matched_intent["responses"]), intent_name, highest_similarity
            
        elif intent_name in ["weather", "time_date"]:
            # Invoke the dynamic handler function
            return matched_intent["handler"](), intent_name, highest_similarity
            
        elif intent_name == "general_knowledge":
            # Find the specific question that matched and fetch its exact answer
            matched_question = self.flat_questions[best_match_idx]
            return matched_intent["responses_mapping"][matched_question], intent_name, highest_similarity


def type_effect(text, delay=0.015):
    """
    Simulates a typewriter visual typing effect for a premium conversational look.
    """
    for char in text:
        sys.stdout.write(char)
        sys.stdout.flush()
        time.sleep(delay)
    print()


def print_welcome_screen():
    """
    Prints a beautiful header and menu of capabilities inside the console.
    """
    print("=" * 65)
    print(f" {Fore.CYAN}{Style.BRIGHT}        *** NLP AI CHATBOT (NLTK & TF-IDF MATCHING) ***        {Style.RESET_ALL}")
    print("=" * 65)
    print(f" {Fore.GREEN}{Style.BRIGHT}NLP Engine Pipeline:{Style.RESET_ALL}")
    print(f"  • {Style.BRIGHT}Tokenization:{Style.RESET_ALL} Segmenting user queries into word tokens.")
    print(f"  • {Style.BRIGHT}Lemmatization:{Style.RESET_ALL} WordNet base-lemma lookup (studies -> study).")
    print(f"  • {Style.BRIGHT}TF-IDF Vectorizer:{Style.RESET_ALL} Converting preprocessed text into number vectors.")
    print(f"  • {Style.BRIGHT}Cosine Similarity:{Style.RESET_ALL} Score-ranking matches in the Knowledge Base.")
    print("-" * 65)
    print(f" {Fore.YELLOW}{Style.BRIGHT}Supported Topics:{Style.RESET_ALL}")
    print("  1. Greetings (hello, hi, hey, good morning)")
    print("  2. Weather forecast details")
    print("  3. Current system Time and Date")
    print("  4. General Knowledge (capitals, speed of light, science)")
    print("  5. Farewell (bye, goodbye, exit)")
    print("-" * 65)
    print(f" {Style.BRIGHT}Tips:{Style.RESET_ALL}")
    print(f"  • Type {Fore.MAGENTA}'/debug'{Style.RESET_ALL} to toggle live NLP tokenization & similarity stats.")
    print(f"  • Type {Fore.RED}'exit'{Style.RESET_ALL} or {Fore.RED}'bye'{Style.RESET_ALL} to shut down the chat.")
    print("=" * 65 + "\n")


def main():
    """
    Main driver method initiating the CLI chat session.
    """
    # Create the chatbot instance
    chatbot = AIChatbot()
    
    # Display greetings
    print_welcome_screen()
    
    # Default state variables
    debug_mode = False
    
    # Starting animation greeting
    sys.stdout.write(f"{Fore.GREEN}{Style.BRIGHT}Bot > {Style.RESET_ALL}")
    type_effect("Hello! I am your AI Chatbot. I've successfully initialized the NLP pipeline. How can I help you today?")
    print()

    # Chat loop
    while True:
        try:
            # User input prompt
            user_input = input(f"{Fore.BLUE}{Style.BRIGHT}You > {Style.RESET_ALL}").strip()
            
            # Skip empty inputs
            if not user_input:
                continue
            
            # Toggle Debug Mode command
            if user_input.lower() == '/debug':
                debug_mode = not debug_mode
                status = f"{Fore.GREEN}ENABLED" if debug_mode else f"{Fore.RED}DISABLED"
                print(f"{Fore.MAGENTA}[System] live NLP Debug Mode is now {status}{Fore.MAGENTA}.{Style.RESET_ALL}\n")
                continue
            
            # Process response
            response, intent, similarity = chatbot.get_response(user_input)
            
            # If debug mode is enabled, print preprocessed outputs and metrics
            if debug_mode:
                preprocessed_tokens = chatbot.preprocess_text(user_input)
                print(f"\n{Fore.MAGENTA}┌─── [NLP DEBUG STATS] ────────────────────────────────────────┐")
                print(f"│ {Fore.WHITE}Preprocessed Tokens :{Style.RESET_ALL} {preprocessed_tokens}")
                print(f"│ {Fore.WHITE}Classified Intent   :{Style.RESET_ALL} {intent}")
                print(f"│ {Fore.WHITE}Cosine Similarity   :{Style.RESET_ALL} {similarity:.4f}")
                print(f"{Fore.MAGENTA}└──────────────────────────────────────────────────────────────┘\n")
            
            # Print bot response
            sys.stdout.write(f"{Fore.GREEN}{Style.BRIGHT}Bot > {Style.RESET_ALL}")
            type_effect(response)
            print()
            
            # Exit loop if a farewell intent was triggered
            if intent == "farewell":
                break
                
        except (KeyboardInterrupt, EOFError):
            print(f"\n\n{Fore.GREEN}{Style.BRIGHT}Bot > {Style.RESET_ALL}Session interrupted. Goodbye!")
            break
            
    print(f"{Fore.BLUE}[System]{Style.RESET_ALL} Chat session terminated successfully.")


if __name__ == "__main__":
    main()
