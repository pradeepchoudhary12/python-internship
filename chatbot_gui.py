"""
================================================================================
✨ MODERN TKINTER DESKTOP GUI FOR AI NLP CHATBOT ✨
================================================================================
File: Task3_Chatbot/chatbot_gui.py
Author: Antigravity AI Assistant
Role: Python Internship Project

This is a complete, self-contained desktop GUI implementation of the NLP Chatbot 
using the Python tkinter library. It uses a modern dark theme inspired by slate 
indigo aesthetics, featuring custom scrollable frames, padded chat bubbles, 
and background worker threads to prevent window freezing during startup.

No external corporate branding is included.
================================================================================
"""

import sys
import time
import random
import string
import threading
from datetime import datetime

# Import Desktop GUI libraries
import tkinter as tk
from tkinter import ttk

# Import Natural Language Processing libraries
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Import mathematical matching libraries
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class AIChatbotBackend:
    """
    Sub-system containing all NLTK and TF-IDF matching mathematical logic.
    Identical matching capabilities to task3_chatbot.py.
    """
    def __init__(self, status_callback=None):
        self.status_callback = status_callback
        self.download_resources()
        self.lemmatizer = WordNetLemmatizer()
        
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
        
        self.flat_questions = []
        self.question_metadata = []
        self.build_flat_corpus()
        
        self.vectorizer = TfidfVectorizer(
            tokenizer=self.preprocess_text, 
            lowercase=False, 
            token_pattern=None
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.flat_questions)

    def update_status(self, text):
        if self.status_callback:
            self.status_callback(text)

    def download_resources(self):
        """
        Downloads NLTK resources. If callback exists, updates UI.
        """
        resources = ['punkt', 'punkt_tab', 'wordnet', 'omw-1.4']
        for res in resources:
            self.update_status(f"Loading NLTK: {res}...")
            try:
                nltk.download(res, quiet=True)
            except Exception:
                pass

    def preprocess_text(self, text):
        """
        Standard pre-processing pipeline matching task3_chatbot.py.
        """
        text = text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        tokens = word_tokenize(text)
        lemmatized_tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        
        # Stopword Filtering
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
        if not filtered_tokens:
            return lemmatized_tokens
        return filtered_tokens

    def build_flat_corpus(self):
        for item in self.corpus:
            for question in item["questions"]:
                self.flat_questions.append(question)
                self.question_metadata.append(item)

    def get_weather_response(self):
        weather_reports = [
            "The weather is currently sunny and warm at 28°C with a gentle breeze.",
            "It is currently a bit cloudy and 22°C with a comfortable humidity level.",
            "It's raining lightly with a temperature of 18°C. A perfect day to stay indoors and chat!",
            "We are experiencing clear blue skies and a pleasant temperature of 25°C."
        ]
        return random.choice(weather_reports)

    def get_time_date_response(self):
        now = datetime.now()
        current_time = now.strftime("%I:%M %p")
        current_date = now.strftime("%A, %B %d, %Y")
        return f"Today is {current_date} and the current local time is {current_time}."

    def get_response(self, user_query):
        """
        Identical intent vector cosine similarity checking logic.
        """
        user_tfidf = self.vectorizer.transform([user_query])
        similarities = cosine_similarity(user_tfidf, self.tfidf_matrix)[0]
        best_match_idx = similarities.argmax()
        highest_similarity = similarities[best_match_idx]
        
        if highest_similarity < 0.25:
            fallback_responses = [
                "I'm sorry, I didn't quite catch that. Could you please rephrase your question?",
                "Hmm, I don't have that information in my database yet. You can ask me about greetings, the weather, current date/time, or basic general knowledge!",
                "I'm still learning! Could you try asking me something else? I can tell you about weather, time, or capital cities.",
                "I'm not sure how to answer that. Try asking something like: 'What is the capital of France?' or 'What is the current time?'"
            ]
            return random.choice(fallback_responses), "fallback", highest_similarity
        
        matched_intent = self.question_metadata[best_match_idx]
        intent_name = matched_intent["intent"]
        
        if intent_name == "greetings":
            return random.choice(matched_intent["responses"]), intent_name, highest_similarity
        elif intent_name == "farewell":
            return random.choice(matched_intent["responses"]), intent_name, highest_similarity
        elif intent_name in ["weather", "time_date"]:
            return matched_intent["handler"](), intent_name, highest_similarity
        elif intent_name == "general_knowledge":
            matched_question = self.flat_questions[best_match_idx]
            return matched_intent["responses_mapping"][matched_question], intent_name, highest_similarity


class ChatbotGUI:
    """
    Tkinter GUI Window class.
    Handles all desktop GUI drawing, thread management, and event handling.
    """
    def __init__(self, root):
        self.root = root
        self.root.title("AI NLP Chatbot")
        self.root.geometry("500x680")
        self.root.minsize(400, 500)
        
        # Modern Dark Slate Indigo Theme Colors
        self.colors = {
            "bg_dark": "#0f0f16",       # Canvas / main window background
            "bg_panel": "#1d1d2b",      # Header and footer panels
            "bg_input": "#27273c",      # Input field box
            "fg_white": "#f1f5f9",      # Standard white text
            "fg_muted": "#94a3b8",      # Secondary slate gray text
            "user_blue": "#3b82f6",     # User bubble blue
            "user_tag": "#93c5fd",      # User label blue
            "bot_gray": "#2e3042",      # Bot bubble slate gray
            "accent_green": "#10b981",  # Active badge green
            "accent_orange": "#f59e0b", # Initializing badge orange
            "border_color": "#3b82f6"   # Entry focus highlight blue
        }
        
        # Configure overall window theme background
        self.root.configure(bg=self.colors["bg_dark"])
        
        # Initialize Backend variable
        self.backend = None
        
        # Draw UI Components
        self.create_widgets()
        
        # Start NLTK Auto-downloader on a background thread to prevent GUI Freeze
        self.start_nlp_init()

    def create_widgets(self):
        """
        Creates all widget structures.
        """
        # --- HEADER PANEL ---
        self.header_panel = tk.Frame(self.root, bg=self.colors["bg_panel"], height=60)
        self.header_panel.pack(fill=tk.X, side=tk.TOP)
        self.header_panel.pack_propagate(False)
        
        # Header Titles
        self.header_title = tk.Label(
            self.header_panel, 
            text="AI Chatbot", 
            font=("Segoe UI", 12, "bold"), 
            bg=self.colors["bg_panel"], 
            fg=self.colors["fg_white"]
        )
        self.header_title.pack(anchor="w", padx=15, pady=(8, 0))
        
        # NLP Engine Status Badge Frame
        self.status_badge = tk.Frame(self.header_panel, bg=self.colors["bg_panel"])
        self.status_badge.pack(anchor="w", padx=15, pady=(2, 8))
        
        # Status Light (Indicator Dot)
        self.status_dot = tk.Label(
            self.status_badge, 
            text="●", 
            font=("Segoe UI", 9), 
            bg=self.colors["bg_panel"], 
            fg=self.colors["accent_orange"]
        )
        self.status_dot.pack(side=tk.LEFT)
        
        # Status Text Description
        self.status_text = tk.Label(
            self.status_badge, 
            text="Loading AI brain...", 
            font=("Segoe UI", 9, "italic"), 
            bg=self.colors["bg_panel"], 
            fg=self.colors["fg_muted"]
        )
        self.status_text.pack(side=tk.LEFT, padx=5)

        # --- SCROLLABLE CHAT DISPLAY ---
        self.canvas_container = tk.Frame(self.root, bg=self.colors["bg_dark"])
        self.canvas_container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.canvas = tk.Canvas(
            self.canvas_container, 
            bg=self.colors["bg_dark"], 
            highlightthickness=0
        )
        self.canvas.pack(fill=tk.BOTH, expand=True, side=tk.LEFT)
        
        self.scrollbar = ttk.Scrollbar(
            self.canvas_container, 
            orient=tk.VERTICAL, 
            command=self.canvas.yview
        )
        self.scrollbar.pack(fill=tk.Y, side=tk.RIGHT)
        
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        
        # Scrollable inner frame that contains all chat bubble rows
        self.chat_display_frame = tk.Frame(self.canvas, bg=self.colors["bg_dark"])
        self.canvas_window = self.canvas.create_window(
            (0, 0), 
            window=self.chat_display_frame, 
            anchor="nw"
        )
        
        # Bind events to adjust inner widths and scroll parameters dynamically
        self.chat_display_frame.bind("<Configure>", self.on_frame_configure)
        self.canvas.bind("<Configure>", self.on_canvas_configure)
        self.canvas.bind_all("<MouseWheel>", self.on_mousewheel)

        # --- INPUT PANEL (FOOTER) ---
        self.footer_panel = tk.Frame(self.root, bg=self.colors["bg_panel"], height=70)
        self.footer_panel.pack(fill=tk.X, side=tk.BOTTOM)
        self.footer_panel.pack_propagate(False)
        
        # Grid configs for input panel
        self.footer_panel.columnconfigure(0, weight=1)
        self.footer_panel.rowconfigure(0, weight=1)
        
        # Input Entry Field (Disabled on start while downloading NLTK)
        self.entry_var = tk.StringVar()
        self.input_field = tk.Entry(
            self.footer_panel,
            textvariable=self.entry_var,
            font=("Segoe UI", 10),
            bg=self.colors["bg_input"],
            fg=self.colors["fg_white"],
            insertbackground=self.colors["fg_white"],  # White text cursor
            relief=tk.FLAT,
            state=tk.DISABLED
        )
        self.input_field.grid(row=0, column=0, sticky="nsew", padx=(15, 10), pady=15)
        
        # Bind keyboard <Return> Enter Key to trigger send
        self.input_field.bind("<Return>", lambda event: self.handle_send())
        
        # Send Button (Disabled on start while downloading NLTK)
        self.send_button = tk.Button(
            self.footer_panel,
            text="Send",
            font=("Segoe UI", 10, "bold"),
            bg=self.colors["user_blue"],
            activebackground="#2563eb",
            fg=self.colors["fg_white"],
            activeforeground=self.colors["fg_white"],
            relief=tk.FLAT,
            state=tk.DISABLED,
            command=self.handle_send,
            cursor="hand2"
        )
        self.send_button.grid(row=0, column=1, sticky="nsew", padx=(0, 15), pady=15)
        
        # Add visual hover effects on Send Button
        self.send_button.bind("<Enter>", lambda e: self.send_button.configure(bg="#2563eb") if self.send_button["state"] == tk.NORMAL else None)
        self.send_button.bind("<Leave>", lambda e: self.send_button.configure(bg=self.colors["user_blue"]) if self.send_button["state"] == tk.NORMAL else None)

    # --- SCROLL & HEIGHT ADJUSTMENT HANDLERS ---
    def on_frame_configure(self, event):
        """
        Triggered when inner frame height changes. Updates scroll region bound limits.
        """
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def on_canvas_configure(self, event):
        """
        Triggered when main window/canvas size changes. Forces the inner frame to expand horizontally.
        """
        self.canvas.itemconfig(self.canvas_window, width=event.width)

    def on_mousewheel(self, event):
        """
        Direct mousewheel scrolling linked to system ticks.
        """
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def scroll_to_bottom(self):
        """
        Scrolls scrollbar down to show the latest chat message.
        """
        self.canvas.yview_moveto(1.0)

    # --- ASYNC RESOURCE LOADER ---
    def start_nlp_init(self):
        """
        Spawns background loader thread for downloading NLTK datasets.
        """
        def thread_worker():
            try:
                # Instantiate NLP engine (auto-downloadspunkt, wordnet, omw-1.4)
                self.backend = AIChatbotBackend(status_callback=self.update_loader_status)
                # Success! Run UI updates in the main Tkinter thread
                self.root.after(0, self.on_nlp_ready)
            except Exception as e:
                self.root.after(0, lambda: self.on_nlp_error(str(e)))

        threading.Thread(target=thread_worker, daemon=True).start()

    def update_loader_status(self, text):
        """
        Callback triggered during background download. Updates text safely.
        """
        self.root.after(0, lambda: self.status_text.configure(text=text))

    def on_nlp_ready(self):
        """
        Triggered once background NLP fits TF-IDF and loads libraries successfully.
        """
        # 1. Update Status Badge (Green dot + Ready status)
        self.status_dot.configure(fg=self.colors["accent_green"])
        self.status_text.configure(text="AI Engine Ready", font=("Segoe UI", 9, "bold"))
        
        # 2. Enable Input Fields
        self.input_field.configure(state=tk.NORMAL)
        self.send_button.configure(state=tk.NORMAL)
        self.input_field.focus_set()
        
        # 3. Post welcoming message in GUI chat bubble
        self.add_message(
            "Hello! I am your AI Chatbot. I've successfully initialized the NLP pipeline. How can I help you today?", 
            is_user=False
        )

    def on_nlp_error(self, err_text):
        """
        Triggered if NLP download fails.
        """
        self.status_dot.configure(fg="#ef4444")
        self.status_text.configure(text=f"Failed to load: {err_text}")

    # --- MESSAGE BUBBLE GENERATION ---
    def add_message(self, text, is_user):
        """
        Constructs and appends a clean visual chat bubble to the display canvas container.
        """
        # Outer container row frame representing this specific line
        row_frame = tk.Frame(self.chat_display_frame, bg=self.colors["bg_dark"])
        row_frame.pack(fill=tk.X, padx=10, pady=5)
        
        if is_user:
            # User bubble on the RIGHT side
            anchor_pos = "e"
            label_fg = self.colors["user_tag"]
            bubble_bg = self.colors["user_blue"]
            sender_name = "You"
            
            # Align user row internal grid/packing to the right
            bubble_align = tk.RIGHT
        else:
            # Bot bubble on the LEFT side
            anchor_pos = "w"
            label_fg = self.colors["fg_muted"]
            bubble_bg = self.colors["bot_gray"]
            sender_name = "AI Chatbot"
            
            # Align bot row internal grid/packing to the left
            bubble_align = tk.LEFT

        # Outer bubble frame container (controls alignment in row)
        bubble_wrapper = tk.Frame(row_frame, bg=self.colors["bg_dark"])
        bubble_wrapper.pack(side=bubble_align, anchor=anchor_pos)
        
        # Sender tag header label (e.g. "You" or "AI Chatbot")
        name_label = tk.Label(
            bubble_wrapper, 
            text=sender_name, 
            font=("Segoe UI", 8, "bold"), 
            bg=self.colors["bg_dark"], 
            fg=label_fg
        )
        name_label.pack(anchor=anchor_pos, padx=5, pady=(0, 2))
        
        # Chat bubble padded body frame
        bubble_body = tk.Frame(bubble_wrapper, bg=bubble_bg, bd=0)
        bubble_body.pack(anchor=anchor_pos)
        
        # Message text label inside bubble body
        message_label = tk.Label(
            bubble_body,
            text=text,
            font=("Segoe UI", 10),
            bg=bubble_bg,
            fg=self.colors["fg_white"],
            justify=tk.LEFT,
            anchor="w",
            wraplength=300,  # Wrap text at 300 pixels wide so it wraps nicely
            padx=12,
            pady=8
        )
        message_label.pack()
        
        # Update frame dimensions and scroll down to the bottom
        self.root.update_idletasks()
        self.scroll_to_bottom()

    # --- SEND EVENT CONTROLLER ---
    def handle_send(self):
        """
        Retrieves user input, routes it to the NLP matcher, and updates UI.
        """
        user_query = self.entry_var.get().strip()
        if not user_query:
            return
            
        # 1. Clear input field immediately
        self.entry_var.set("")
        
        # 2. Append User message bubble
        self.add_message(user_query, is_user=True)
        
        # 3. Toggle entry inputs temporarily during processing
        self.input_field.configure(state=tk.DISABLED)
        self.send_button.configure(state=tk.DISABLED)
        
        # 4. Trigger bot response calculation
        def process_response():
            # Call our NLP similarity engine
            response, intent, similarity = self.backend.get_response(user_query)
            
            # Print debug stats to console silently for developer's convenience
            print(f"[NLP GUI Debug] Query='{user_query}' Intent='{intent}' Similarity={similarity:.4f}")
            
            # Re-enable inputs and post bot response bubble in GUI thread
            def post_to_gui():
                self.input_field.configure(state=tk.NORMAL)
                self.send_button.configure(state=tk.NORMAL)
                self.input_field.focus_set()
                
                # Append bot response bubble
                self.add_message(response, is_user=False)
                
                # If farewell intent is matched, schedule application close after 2.5 seconds
                if intent == "farewell":
                    self.status_dot.configure(fg=self.colors["fg_muted"])
                    self.status_text.configure(text="Terminating chat...")
                    self.input_field.configure(state=tk.DISABLED)
                    self.send_button.configure(state=tk.DISABLED)
                    self.root.after(2500, self.root.destroy)

            self.root.after(0, post_to_gui)

        # Run bot processing in background thread to prevent UI freezing/lag
        threading.Thread(target=process_response, daemon=True).start()


def main():
    """
    Main driver method launching the Tkinter event loop.
    """
    root = tk.Tk()
    app = ChatbotGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
