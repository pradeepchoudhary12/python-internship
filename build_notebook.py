import json
import os

def create_notebook():
    notebook = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

    # 1. Introduction
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Machine Learning Project: Spam Email Detection\n",
            "\n",
            "Welcome to this complete, step-by-step Machine Learning project for **Spam Email Detection**! \n",
            "\n",
            "As an intern or a beginner in Python and Data Science, this project is designed to give you hands-on experience building a fully-functional **Natural Language Processing (NLP)** classification pipeline using **scikit-learn**.\n",
            "\n",
            "### 🎯 Project Goal\n",
            "To build a machine learning model that can automatically analyze the text content of an email and classify it into one of two categories:\n",
            "- **Ham**: A legitimate, normal email (non-spam).\n",
            "- **Spam**: An unsolicited, promotional, or malicious email.\n",
            "\n",
            "---\n",
            "\n",
            "### 🛠️ The Machine Learning Pipeline\n",
            "We will build our project step-by-step through the following stages:\n",
            "1. **Data Loading and Exploration**: Loading and exploring our custom email dataset.\n",
            "2. **Text Preprocessing**: Cleaning the raw email text and converting it into numeric features using **TF-IDF Vectorization**.\n",
            "3. **Train/Test Split**: Splitting our dataset (80% for training, 20% for testing) to evaluate our model's performance on unseen data.\n",
            "4. **Train Naive Bayes Classifier**: Training a **Multinomial Naive Bayes** model, a powerful and popular classifier for text data.\n",
            "5. **Model Evaluation**: Evaluating the performance using metrics like **Accuracy**, **Precision**, **Recall**, and **F1-Score**.\n",
            "6. **Confusion Matrix Visualization**: Creating a visually stunning heatmap using **Seaborn** to see exactly where the model succeeded and failed.\n",
            "7. **Testing with Custom Examples**: Testing our trained model with 5 custom, real-world email examples.\n",
            "\n",
            "Let's get started by setting up our environment and importing all required libraries!"
        ]
    })

    # 2. Imports and Setup
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Setup & Libraries Import\n",
            "\n",
            "Before we begin, we need to import the core libraries that we will use throughout this pipeline:\n",
            "- **pandas**: For handling our dataset as a tabular DataFrame.\n",
            "- **numpy**: For numerical operations.\n",
            "- **matplotlib & seaborn**: For plotting high-quality data visualizations.\n",
            "- **scikit-learn**: Our main machine learning library that provides data splitting, vectorization, modeling, and evaluation utilities.\n",
            "\n",
            "If any library is missing on your system, you can install it using:\n",
            "```bash\n",
            "pip install pandas numpy scikit-learn matplotlib seaborn\n",
            "```"
        ]
    })

    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Import core data handling and visualization libraries\n",
            "import pandas as pd\n",
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "import string\n",
            "import re\n",
            "\n",
            "# Import scikit-learn utilities and machine learning model\n",
            "from sklearn.model_selection import train_test_split\n",
            "from sklearn.feature_extraction.text import TfidfVectorizer\n",
            "from sklearn.naive_bayes import MultinomialNB\n",
            "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix\n",
            "\n",
            "# Configure visual styling for nice plots\n",
            "sns.set_theme(style=\"whitegrid\")\n",
            "plt.rcParams[\"figure.figsize\"] = (8, 6)\n",
            "plt.rcParams[\"font.size\"] = 12\n",
            "\n",
            "print(\"✅ All libraries imported successfully! Ready to build the pipeline.\")"
        ]
    })

    # 3. Dataset Generation
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Dataset Generation & Export\n",
            "\n",
            "To simulate a real-world pipeline, we will programmatically generate a highly realistic dataset of **100 emails**:\n",
            "- **50 Ham emails**: Standard business, personal, study, and office communication examples.\n",
            "- **50 Spam emails**: Unsolicited advertisements, financial scams, lottery wins, and phishing warnings.\n",
            "\n",
            "We will save this dataset into a CSV file called `emails.csv` and then load it in Step 1, exactly as you would do in an industry-level project."
        ]
    })

    # We will generate the dataset dynamically in this code cell.
    # To keep code clean, we define lists of ham and spam emails.
    ham_emails = [
        "Hey team, just a reminder that our weekly sync is scheduled for tomorrow at 10 AM. Please update your slides.",
        "Hi, could you please review the pull request for the login page? I've addressed all comments.",
        "Thanks for the feedback on the report. I will make the edits and send it back by Friday.",
        "Hi Sarah, are we still on for lunch today? Let me know where you'd like to meet.",
        "Dear students, the slides for lecture 5 have been uploaded to the portal. Please review before next class.",
        "Hello, I wanted to follow up on our discussion yesterday about the new project roadmap. Let me know your thoughts.",
        "Hey! Just wanted to say congrats on the promotion! Well deserved, buddy.",
        "Hi John, could you send me the latest version of the budget spreadsheet? Thanks!",
        "Can you join the Zoom meeting now? We are waiting for you to start the presentation.",
        "Hi team, here is the recap of today's standup. Let me know if I missed anything.",
        "Dear Customer, your package has been delivered to the front desk. Let us know if you have any questions.",
        "Hi Alice, could you please share the design mockups for the dashboard? The client wants to see them.",
        "Hey, just checking if you have time for a quick 10-minute call this afternoon to discuss the bug fixes?",
        "Thanks for submitting the internship application. We are currently reviewing all profiles and will get back to you soon.",
        "Hi everyone, the office will be closed this Friday for the public holiday. Enjoy your long weekend!",
        "Hello, here is the invoice for the software subscription of this month. Please let us know if there are any discrepancies.",
        "Hi Mark, your dental appointment is confirmed for Tuesday at 3:00 PM. Please arrive 10 minutes early.",
        "Hey, did you leave your notebook in the conference room? I found one here with your name on it.",
        "Hi, the draft proposal looks great. Just a few minor typos on page 3. Otherwise, good to go.",
        "Hello team, please remember to submit your timesheets by the end of the day. Thanks!",
        "Hi, the server maintenance is complete. All systems are back online and fully functional.",
        "Hey, let me know when you're free this week to grab coffee and catch up. It's been a while!",
        "Hi, can you verify if this user account is active in the database? They are reporting login issues.",
        "Dear employee, the new health insurance benefits guide has been shared. Please read and choose your plan.",
        "Hi, the test suite passed successfully on the staging environment. Ready for production deployment.",
        "Hey! I'll be a bit late to the meeting today, about 10 minutes. Please start without me.",
        "Hi, here are the action items from our meeting with the client today. Let's assign tasks.",
        "Dear student, your grade for Assignment 2 has been posted on the dashboard. Excellent work!",
        "Hi, could you please sign the NDA document I sent via DocuSign? We need it before we start.",
        "Hey team, the QA team found a blocker bug in the latest build. Let's hop on a call to debug.",
        "Hi, can you update the API documentation with the new endpoints? The front-end team needs it.",
        "Hello, we would like to invite you for a second-round interview next Wednesday at 2 PM. Let us know if that works.",
        "Hi, I checked the server logs and it seems the error was caused by a database timeout. I am investigating.",
        "Hey, can you bring the extra monitor from the storage room? I need it for testing. Thanks!",
        "Hi team, we've achieved our sales targets for this quarter! Congratulations to everyone for the hard work.",
        "Hi, the client approved the final design. We can now start the development phase.",
        "Hey, are you going to the tech meetup tonight? It starts at 7 PM downtown.",
        "Hi, could you please reset the password for my test account? The username is test_user_12.",
        "Dear all, please find attached the newsletter for this month. Lots of exciting updates!",
        "Hi, I have reviewed the code changes. Everything looks clean and well-structured. Merging now.",
        "Hey, did you get a chance to look at the draft deck for the investor meeting?",
        "Hi, your reservation at the Italian Restaurant is confirmed for tonight at 7:30 PM. See you there!",
        "Dear user, your subscription has been successfully renewed. Thank you for your continued support.",
        "Hi, the client has requested some changes to the color scheme of the app. Let's discuss.",
        "Hey, I left my keys on your desk. Can you please keep them safe until tomorrow? Thanks!",
        "Hi team, the project deadline has been extended by one week. Let's make sure we polish all features.",
        "Hi, can you please upload the latest video assets to the shared Google Drive folder?",
        "Dear applicant, thank you for participating in our technical test. Here is the feedback from our engineers.",
        "Hi, the marketing team is asking for the user analytics report. Can you export it from the portal?",
        "Hey, let's meet in the lobby at 5 PM so we can head to the team dinner together. See you!"
    ]

    spam_emails = [
        "CONGRATULATIONS! You have been selected as the lucky winner of a $1,000,000 cash prize! Click here to claim now!",
        "Urgent: Your bank account has been temporarily suspended due to suspicious activity. Verify your identity immediately!",
        "Earn $5000 a day from the comfort of your home! No experience required. Sign up today and start earning!",
        "Get cheap medications online! No prescription needed. 100% discreet shipping and massive discounts!",
        "Double your crypto investment in just 24 hours! Safe, secure, and guaranteed returns. Act fast!",
        "DEAR BENEFICIARY, I am the director of the Central Bank. We have your inheritance funds ready for transfer.",
        "Lose 10 pounds in 1 week with our revolutionary new diet pill! Try it risk-free today!",
        "Get pre-approved for a low-interest personal loan up to $50,000 today! Bad credit accepted. Apply now!",
        "Your computer has been infected with a virus! Download this free antivirus software immediately to protect your files.",
        "Final Notice: Your vehicle warranty is about to expire. Call now to renew and save thousands!",
        "Unlock the secrets to wealth! Learn how to make millions in real estate with our exclusive webinar.",
        "Buy high-quality luxury watches at 90% off! Rolex, Omega, Cartier. Order now for free worldwide shipping!",
        "Urgent business proposal: We need a reliable partner to transfer $25 million out of the country. 30% commission.",
        "Exclusive offer: Save 80% on all web hosting plans! Limited time only. Click here to get started.",
        "Get the body you've always wanted! Our new miracle supplement melts fat while you sleep. Buy now!",
        "Important notice: Your Netflix account has been suspended. Please update your payment details immediately.",
        "Congratulations! You've won a free iPad! Just fill out this short survey to claim your prize.",
        "Are you struggling with debt? We can reduce your monthly payments by up to 50%! Get a free consultation.",
        "Increase your website traffic by 10x! Guaranteed SEO results with our expert team. Contact us today!",
        "Make money while you sleep! Join our automated trading system and watch your profits grow daily.",
        "Dear customer, your Amazon account has locked for security reasons. Click here to unlock it now.",
        "Big sale! Up to 70% off on all winter apparel. Free shipping on orders over $50. Shop now!",
        "Instant approval credit card! Get up to $10,000 credit limit with zero interest for the first year.",
        "Discover the secret to looking 10 years younger! Try our new anti-aging cream today for free.",
        "Urgent security alert: Someone logged into your account from Russia. If this wasn't you, reset your password.",
        "Win a luxury vacation to Hawaii! Flight and hotel fully covered. Enter the sweepstakes now!",
        "Cheap software deals! Get Windows 11, MS Office, and Photoshop for pennies. Download instantly!",
        "Attention: Your IRS tax refund is ready. Click the link to submit your details and receive your refund.",
        "Eliminate your electricity bill with our new solar energy program! Find out if you qualify for zero down.",
        "Get paid to test websites! Earn up to $30 per hour in your spare time. Sign up to start today.",
        "Boost your brain power! Our all-natural focus supplements will double your productivity. Try today!",
        "Refinance your mortgage today and lock in the lowest interest rates in history! Save hundreds monthly.",
        "You have one unread notification from a gorgeous single near you! Click here to chat with her now.",
        "Need cash fast? Get a payday loan up to $1000 in your bank account within 1 hour! Apply online.",
        "Amazing investment opportunity! Buy shares in our high-growth startup before it goes public.",
        "Congratulations! Your email address has won the international lottery prize of $500,000!",
        "Stop balding now! Our hair regrowth formula is clinically proven to restore your hair. Order today!",
        "Exclusive VIP Casino Bonus! Get 200 free spins and a 100% matching deposit bonus. Join today!",
        "Dear recipient, please read this urgent business request regarding a fund transfer of $10.5 million.",
        "Your Apple ID has been locked for security reasons. Please verify your billing information to unlock.",
        "Start earning passive income with affiliate marketing! Join our free training and copy our strategy.",
        "Get a college degree in just 4 weeks! Fully accredited online programs. No studying required.",
        "Special promotional offer: Buy one get two free on all designer perfumes! Sale ends tonight.",
        "Earn cash back on every purchase! Download our shopping assistant app and start saving today.",
        "Urgent notification: Your package could not be delivered due to incorrect address. Click to correct.",
        "Become a certified life coach in 3 days! Sign up for our intensive online bootcamp today.",
        "Make your computer run 5x faster! Download our award-winning cleaning tool for free.",
        "Unlock secret features on your phone! Get this amazing app today for 90% off.",
        "Congratulations, your application for the high-limit gold card has been pre-approved! Claim now.",
        "Urgent warning: Your domain registration is expiring today. Renew immediately to prevent downtime."
    ]

    # Convert dataset representation into source code for the notebook cell
    dataset_code = [
        "# List of 50 Ham emails (legitimate, non-spam)\n",
        "ham_emails = " + json.dumps(ham_emails, indent=4) + "\n\n",
        "# List of 50 Spam emails\n",
        "spam_emails = " + json.dumps(spam_emails, indent=4) + "\n\n",
        "# Create a pandas DataFrame\n",
        "data = []\n",
        "for text in ham_emails:\n",
        "    data.append({\"text\": text, \"label\": \"ham\"})\n",
        "for text in spam_emails:\n",
        "    data.append({\"text\": text, \"label\": \"spam\"})\n",
        "\n",
        "df_generated = pd.DataFrame(data)\n",
        "\n",
        "# Shuffle the dataset to mix spam and ham naturally\n",
        "df_generated = df_generated.sample(frac=1, random_state=42).reset_index(drop=True)\n",
        "\n",
        "# Save the dataset to a CSV file\n",
        "df_generated.to_csv(\"emails_dataset.csv\", index=False)\n",
        "print(f\"🎉 Realistic dataset generated successfully and saved to 'emails_dataset.csv'! Total samples: {len(df_generated)}\")\n",
        "print(f\"- Ham samples: {len(ham_emails)}\")\n",
        "print(f\"- Spam samples: {len(spam_emails)}\")"
    ]

    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dataset_code
    })

    # Step 1: Data Loading & Exploration
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "\n",
            "## Step 1: Data Loading and Exploration\n",
            "\n",
            "In this step, we will load our generated `emails_dataset.csv` file using pandas. \n",
            "\n",
            "**Data Exploration** (also known as Exploratory Data Analysis or **EDA**) is a crucial first step in any machine learning task. It helps us understand:\n",
            "1. **The size of our data**: How many samples and columns we have.\n",
            "2. **Class distribution**: Is the dataset balanced, or do we have much more of one class than the other?\n",
            "3. **What the text looks like**: Inspecting a few rows to understand the structure of emails."
        ]
    })

    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Load the generated dataset from the CSV file\n",
            "df = pd.read_csv(\"emails_dataset.csv\")\n",
            "\n",
            "# Explore the structure of the dataset\n",
            "print(\"📊 Dataset Overview:\")\n",
            "print(f\"- Number of Rows (Emails): {df.shape[0]}\")\n",
            "print(f\"- Number of Columns: {df.shape[1]}\")\n",
            "print(f\"- Column Names: {list(df.columns)}\\n\")\n",
            "\n",
            "# Show the first 5 rows of our dataset\n",
            "print(\"🔍 First 5 rows of the dataset:\")\n",
            "display(df.head())\n",
            "\n",
            "# Explore class distribution (how many ham vs spam)\n",
            "print(\"\\n⚖️ Class Distribution:\")\n",
            "class_counts = df[\"label\"].value_counts()\n",
            "print(class_counts)\n",
            "print(f\"Ham percentage: {class_counts['ham'] / len(df) * 100:.1f}%\")\n",
            "print(f\"Spam percentage: {class_counts['spam'] / len(df) * 100:.1f}%\")"
        ]
    })

    # Plot Class Distribution
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Visualizing Class Balance\n",
            "\n",
            "Let's create a beautiful bar plot using **Seaborn** to visually check the balance of our labels. \n",
            "Having a balanced dataset is essential because if our model sees 99% ham and only 1% spam, it could simply learn to predict 'ham' every time and get 99% accuracy while failing to detect any spam emails. \n",
            "\n",
            "Fortunately, our generated dataset is perfectly balanced with **50% Ham** and **50% Spam**!"
        ]
    })

    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Set standard seaborn color palette\n",
            "palette = [\"#4A90E2\", \"#E25B4A\"] # Elegant blue for ham, soft red for spam\n",
            "\n",
            "# Create a beautiful bar chart representing count of ham vs spam\n",
            "ax = sns.countplot(data=df, x=\"label\", hue=\"label\", palette=palette, legend=False)\n",
            "plt.title(\"Class Distribution (Ham vs. Spam)\", fontsize=16, fontweight=\"bold\", pad=15)\n",
            "plt.xlabel(\"Email Label\", fontsize=13)\n",
            "plt.ylabel(\"Number of Emails\", fontsize=13)\n",
            "\n",
            "# Add exact counts on top of each bar for clarity\n",
            "for p in ax.patches:\n",
            "    ax.annotate(f'{int(p.get_height())}', \n",
            "                (p.get_x() + p.get_width() / 2., p.get_height()), \n",
            "                ha='center', va='center', \n",
            "                xytext=(0, 8), \n",
            "                textcoords='offset points', \n",
            "                fontweight='bold')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    })

    # Step 2: Text Preprocessing & Vectorization
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "\n",
            "## Step 2: Text Preprocessing and TF-IDF Vectorization\n",
            "\n",
            "Machine learning algorithms cannot read raw text directly. They require numbers as input. \n",
            "Therefore, we must convert our raw email text into a numeric representation. This consists of two phases:\n",
            "\n",
            "### 1. Cleaning the Text\n",
            "We will clean our emails by:\n",
            "- Converting all text to **lowercase** so that words like \"Winner\" and \"winner\" are treated identically.\n",
            "- **Removing punctuation and special characters** (like `!`, `$`, `?`, etc.) which might not contain significant semantic value.\n",
            "\n",
            "### 2. Feature Extraction (TF-IDF Vectorization)\n",
            "We will use a technique called **TF-IDF (Term Frequency-Inverse Document Frequency)**:\n",
            "- **Term Frequency (TF)**: Measures how frequently a word appears in a specific email (e.g., if \"lottery\" appears 3 times in an email, it's highly important for that email).\n",
            "- **Inverse Document Frequency (IDF)**: Down-weights common words that appear across *almost all* emails (e.g., words like \"the\", \"and\", \"is\" appear everywhere and aren't useful in distinguishing spam from ham).\n",
            "\n",
            "This turns our text into a high-dimensional matrix of numerical weights!"
        ]
    })

    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def clean_text(text):\n",
            "    \"\"\"\n",
            "    Cleans input text by lowercasing, removing punctuation, and replacing \n",
            "    multiple spaces with a single space.\n",
            "    \"\"\"\n",
            "    # Convert to lowercase\n",
            "    text = text.lower()\n",
            "    \n",
            "    # Remove punctuation using regex\n",
            "    text = re.sub(f\"[{re.escape(string.punctuation)}]\", \" \", text)\n",
            "    \n",
            "    # Remove extra spaces/newlines\n",
            "    text = re.sub(r\"\\s+\", \" \", text).strip()\n",
            "    \n",
            "    return text\n",
            "\n",
            "# Apply text cleaning to our dataframe\n",
            "df[\"cleaned_text\"] = df[\"text\"].apply(clean_text)\n",
            "\n",
            "# Show comparison before and after cleaning\n",
            "print(\"✨ Text Cleaning Comparison:\")\n",
            "print(f\"Raw:   \\\"{df['text'].iloc[0]}\\\"\")\n",
            "print(f\"Clean: \\\"{df['cleaned_text'].iloc[0]}\\\"\\n\")\n",
            "\n",
            "# Initialize the TfidfVectorizer\n",
            "# stop_words='english' automatically filters out highly common english words like 'the', 'and', 'is' \n",
            "vectorizer = TfidfVectorizer(stop_words='english')\n",
            "\n",
            "# Fit vectorizer on cleaned text and transform it into numerical features\n",
            "X = vectorizer.fit_transform(df[\"cleaned_text\"])\n",
            "\n",
            "# Convert label text to numbers: 'ham' -> 0, 'spam' -> 1\n",
            "y = df[\"label\"].map({\"ham\": 0, \"spam\": 1})\n",
            "\n",
            "print(\"📐 Numeric Matrix Dimensions (X):\")\n",
            "print(f\"- Number of Samples (Rows): {X.shape[0]}\")\n",
            "print(f\"- Number of Unique Words (Columns): {X.shape[1]}\")\n",
            "print(\"\\n🚀 Text preprocessed and converted into TF-IDF numerical vectors successfully!\")"
        ]
    })

    # Step 3: Train/Test Split
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "\n",
            "## Step 3: Train/Test Split\n",
            "\n",
            "To build a model that performs well in the real world, we must ensure it doesn't just memorize the data we show it (this is called **overfitting**). \n",
            "\n",
            "To test if our model can generalized to unseen emails, we split our dataset into two sets:\n",
            "1. **Training Set (80%)**: Used to teach the model how to recognize spam vs. ham.\n",
            "2. **Testing Set (20%)**: Kept hidden during training, and used solely to evaluate how well our model performs on brand new data.\n",
            "\n",
            "We will use scikit-learn's `train_test_split` with a fixed `random_state` so that our split is reproducible."
        ]
    })

    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Perform the 80/20 train/test split\n",
            "# test_size=0.2 means 20% of data will be kept for testing\n",
            "# random_state=42 is like setting a seed, ensuring we get the exact same split every time we run this cell\n",
            "X_train, X_test, y_train, y_test = train_test_split(\n",
            "    X, y, test_size=0.2, random_state=42, stratify=y\n",
            ")\n",
            "\n",
            "# Inspect sizes of the resulting datasets\n",
            "print(\"✂️ Train/Test Split Summary:\")\n",
            "print(f\"- Total dataset size: {X.shape[0]} samples\")\n",
            "print(f\"- Training set size: {X_train.shape[0]} samples (80%)\")\n",
            "print(f\"- Testing set size: {X_test.shape[0]} samples (20%)\")\n",
            "\n",
            "print(f\"\\n🔍 Class balance in training set:\\n{y_train.value_counts()}\")\n",
            "print(f\"🔍 Class balance in testing set:\\n{y_test.value_counts()}\")"
        ]
    })

    # Step 4: Train Naive Bayes Classifier
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "\n",
            "## Step 4: Train Naive Bayes Classifier\n",
            "\n",
            "Now it is time to build and train our Machine Learning model! \n",
            "\n",
            "We are using the **Multinomial Naive Bayes Classifier**:\n",
            "- **Why Naive Bayes?** It is highly popular, incredibly fast, and exceptionally powerful for text classification tasks (like spam filtering, sentiment analysis, etc.).\n",
            "- **How does it work?** It uses probability theory (Bayes' Theorem) to calculate the likelihood that an email belongs to \"spam\" vs. \"ham\" based on the words it contains.\n",
            "- **Why \"Naive\"?** It is called naive because it assumes that the occurrence of each word in a document is completely independent of all other words (e.g., it assumes \"cash\" appearing in an email has no correlation with \"prize\" appearing in the same email). In reality, words do depend on each other, but this simple assumption works exceptionally well in practice!"
        ]
    })

    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Initialize the Multinomial Naive Bayes model\n",
            "nb_classifier = MultinomialNB()\n",
            "\n",
            "# Train (fit) the model using the training features and training labels\n",
            "nb_classifier.fit(X_train, y_train)\n",
            "\n",
            "print(\"🏋️‍♂️ Naive Bayes model training complete! The model has successfully learned from the training data.\")"
        ]
    })

    # Step 5: Model Evaluation
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "\n",
            "## Step 5: Model Evaluation\n",
            "\n",
            "To evaluate how well our model has learned, we make predictions on our hidden **Test Set** (`X_test`) and compare them with the actual true labels (`y_test`). \n",
            "\n",
            "We will calculate four essential evaluation metrics:\n",
            "1. **Accuracy**: The percentage of correctly predicted emails out of the total test emails.\n",
            "   $$\\text{Accuracy} = \\frac{\\text{Correct Predictions}}{\\text{Total Predictions}}$$\n",
            "2. **Precision**: Out of all emails our model *predicted* as spam, how many were actually spam? (High precision means very few false alarms, i.e., ham emails flagged as spam).\n",
            "   $$\\text{Precision} = \\frac{\\text{True Spams}}{\\text{True Spams} + \\text{False Spams (False Alarms)}}$$\n",
            "3. **Recall (Sensitivity)**: Out of all *actual* spam emails in the test set, how many did the model manage to catch? (High recall means very few spam emails slipped through to the inbox).\n",
            "   $$\\text{Recall} = \\frac{\\text{True Spams}}{\\text{True Spams} + \\text{False Hams (Slipped Through)}}$$\n",
            "4. **F1-Score**: The harmonic mean of Precision and Recall, which gives a balanced overview of our model's performance on both fronts."
        ]
    })

    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Make predictions on the test set\n",
            "y_pred = nb_classifier.predict(X_test)\n",
            "\n",
            "# Calculate evaluation metrics\n",
            "accuracy = accuracy_score(y_test, y_pred)\n",
            "precision = precision_score(y_test, y_pred)\n",
            "recall = recall_score(y_test, y_pred)\n",
            "f1 = f1_score(y_test, y_pred)\n",
            "\n",
            "print(\"📈 Evaluation Metrics:\")\n",
            "print(f\"- Accuracy:  {accuracy * 100:.1f}%\")\n",
            "print(f\"- Precision: {precision * 100:.1f}%\")\n",
            "print(f\"- Recall:    {recall * 100:.1f}%\")\n",
            "print(f\"- F1-Score:  {f1 * 100:.1f}%\\n\")\n",
            "\n",
            "# Print the complete classification report\n",
            "print(\"📋 Detailed Classification Report:\")\n",
            "print(classification_report(y_test, y_pred, target_names=[\"ham\", \"spam\"]))\n"
        ]
    })

    # Step 6: Confusion Matrix Visualization
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "\n",
            "## Step 6: Confusion Matrix Visualization\n",
            "\n",
            "A **Confusion Matrix** is a neat table layout that allows us to visualize the performance of our classification model in detail. \n",
            "It maps out:\n",
            "- **True Negatives (TN)**: Actual ham emails that our model correctly predicted as **ham**.\n",
            "- **False Positives (FP) [False Alarms]**: Actual ham emails that our model incorrectly predicted as **spam**.\n",
            "- **False Negatives (FN) [Slipped Through]**: Actual spam emails that our model incorrectly predicted as **ham**.\n",
            "- **True Positives (TP)**: Actual spam emails that our model correctly predicted as **spam**.\n",
            "\n",
            "We will generate a visual heatmap using **Seaborn** to make this matrix look clear, beautiful, and highly intuitive to read!"
        ]
    })

    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Compute the confusion matrix\n",
            "cm = confusion_matrix(y_test, y_pred)\n",
            "\n",
            "# Create a beautiful heatmap visualization using Seaborn\n",
            "plt.figure(figsize=(7, 5.5))\n",
            "sns.heatmap(\n",
            "    cm, \n",
            "    annot=True,              # Show numbers inside the cells\n",
            "    fmt=\"d\",                 # Format as integers (decimal)\n",
            "    cmap=\"Blues\",            # Color map style\n",
            "    xticklabels=[\"Predicted Ham\", \"Predicted Spam\"], \n",
            "    yticklabels=[\"Actual Ham\", \"Actual Spam\"],\n",
            "    cbar=False,              # Hide the color scale bar for cleaner look\n",
            "    annot_kws={\"size\": 16, \"weight\": \"bold\"} # Customize font size and weight inside cell\n",
            ")\n",
            "\n",
            "plt.title(\"Confusion Matrix Heatmap\", fontsize=16, fontweight=\"bold\", pad=15)\n",
            "plt.ylabel(\"True Class\", fontsize=13)\n",
            "plt.xlabel(\"Predicted Class\", fontsize=13)\n",
            "plt.tight_layout()\n",
            "\n",
            "# Save the figure as an image for reference\n",
            "plt.savefig(\"confusion_matrix.png\", dpi=300)\n",
            "plt.show()\n",
            "\n",
            "print(\"📸 Confusion Matrix heatmap created and saved as 'confusion_matrix.png'!\")"
        ]
    })

    # Step 7: Test with 5 Custom Examples
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "\n",
            "## Step 7: Testing with 5 Custom Email Examples\n",
            "\n",
            "Now for the most fun part! Let's put our trained machine learning model to the test with 5 completely new, custom email examples. \n",
            "We will include a mix of obvious spam, subtle phishing, standard work emails, and personal messages to see how robustly our Naive Bayes classifier behaves.\n",
            "\n",
            "To test these, we must run them through the exact same processing pipeline:\n",
            "1. **Clean** the text using `clean_text()`.\n",
            "2. **Vectorize** the cleaned text using the *same* TF-IDF vectorizer (using `.transform()`, NOT `.fit_transform()`).\n",
            "3. **Predict** the class using `nb_classifier.predict()`.\n",
            "4. Get prediction probability using `nb_classifier.predict_proba()` to see how confident our model is!"
        ]
    })

    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Define 5 custom email examples\n",
            "custom_emails = [\n",
            "    # Example 1: Standard business communication\n",
            "    \"Hello, please review the attach agenda for our next project review. Let me know if you want to add any topics.\",\n",
            "    \n",
            "    # Example 2: Financial promotional spam\n",
            "    \"Get pre-approved for an instant cash loan today with 0% interest rate for the first month! Click this link to apply.\",\n",
            "    \n",
            "    # Example 3: Friendly check-in\n",
            "    \"Hey there! It was great catching up yesterday. Let me know when you are free for coffee again.\",\n",
            "    \n",
            "    # Example 4: Phishing/Warning Spam\n",
            "    \"URGENT: Suspicious login detected from your Amazon account. Reset your password immediately at our secure portal!\",\n",
            "    \n",
            "    # Example 5: Internship-related Ham\n",
            "    \"Dear intern, please submit your mid-term project report to the dashboard by Friday. Keep up the excellent work!\"\n",
            "]\n",
            "\n",
            "print(\"🔮 Making Predictions on Custom Email Examples:\\n\")\n",
            "\n",
            "# Run each email through our pipeline\n",
            "for i, email in enumerate(custom_emails, 1):\n",
            "    # 1. Clean the email text\n",
            "    cleaned = clean_text(email)\n",
            "    \n",
            "    # 2. Vectorize the cleaned text (Transform only!)\n",
            "    vectorized = vectorizer.transform([cleaned])\n",
            "    \n",
            "    # 3. Predict the label (0 = ham, 1 = spam)\n",
            "    pred_code = nb_classifier.predict(vectorized)[0]\n",
            "    label = \"SPAM 🚨\" if pred_code == 1 else \"HAM ✅\"\n",
            "    \n",
            "    # 4. Calculate prediction confidence (probability)\n",
            "    probabilities = nb_classifier.predict_proba(vectorized)[0]\n",
            "    confidence = probabilities[pred_code] * 100\n",
            "    \n",
            "    # Display findings in a beautifully structured way\n",
            "    print(f\"📧 Email #{i}:\")\n",
            "    print(f\"  Content:    \\\"{email}\\\"\")\n",
            "    print(f\"  Prediction: {label} (Confidence: {confidence:.2f}%)\")\n",
            "    print(\"-\" * 80)"
        ]
    })

    # Conclusion
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "\n",
            "## Conclusion and Takeaways\n",
            "\n",
            "Congratulations on successfully completing this Spam Email Detection project! 🎉\n",
            "\n",
            "### What We Accomplished:\n",
            "1. **Created a Custom Dataset**: Generated a balanced dataset of 100 realistic spam and ham emails, saving it to a CSV file.\n",
            "2. **Loaded & Visualized Data**: Used **pandas** to load and explore data features and **seaborn** to visualize class balances.\n",
            "3. **Text Preprocessing**: Lowercased and cleaned text and applied **TF-IDF Vectorization** to convert textual content into numeric features.\n",
            "4. **Train/Test Split**: Split data into training and validation sets to ensure unbiased evaluations.\n",
            "5. **Trained Naive Bayes**: Built a robust classification engine using a **Multinomial Naive Bayes** classifier.\n",
            "6. **Evaluated & Visualized Results**: Generated accuracy, precision, recall, and F1-score report, and visualized results cleanly using a **Confusion Matrix Heatmap**.\n",
            "7. **Real-world Test**: Proved the model's reliability with 5 completely new, custom emails.\n",
            "\n",
            "### 🚀 Next Steps for a Beginner:\n",
            "If you want to expand this project further to impress your mentors, you can:\n",
            "- **Add more features**: Try using different n-gram ranges in `TfidfVectorizer` (e.g., `ngram_range=(1, 2)` to capture two-word combinations like \"pre approved\").\n",
            "- **Compare classifiers**: Try other classifiers from scikit-learn like Logistic Regression (`LogisticRegression`) or Support Vector Machines (`SVC`) and compare their accuracy scores.\n",
            "- **Use a larger external dataset**: Download the famous [SMS Spam Collection Dataset](https://archive.ics.uci.edu/ml/datasets/sms+spam+collection) or [SpamAssassin Dataset](https://spamassassin.apache.org/old/publiccorpus/) and run this exact pipeline on thousands of samples!\n",
            "\n",
            "Keep coding, exploring, and building amazing Machine Learning projects! 💻🔥"
        ]
    })

    # Save notebook to disk
    os.makedirs("Task4_ML", exist_ok=True)
    with open("Task4_ML/spam_detection.ipynb", "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2, ensure_ascii=False)
    print("Notebook 'Task4_ML/spam_detection.ipynb' successfully constructed!")

if __name__ == "__main__":
    create_notebook()
