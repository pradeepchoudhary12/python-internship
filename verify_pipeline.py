import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import string
import re
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

print("1. Testing Imports: PASSED")

# List of 50 Ham emails (legitimate, non-spam)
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

# List of 50 Spam emails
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

# Create DataFrame
data = []
for text in ham_emails:
    data.append({"text": text, "label": "ham"})
for text in spam_emails:
    data.append({"text": text, "label": "spam"})

df_generated = pd.DataFrame(data)
df_generated = df_generated.sample(frac=1, random_state=42).reset_index(drop=True)

# Save to Task4_ML dir to keep everything self-contained
df_generated.to_csv("Task4_ML/emails_dataset.csv", index=False)
print("2. Dataset Generation & Saving: PASSED")

# Step 1: Data Loading & Exploration
df = pd.read_csv("Task4_ML/emails_dataset.csv")
print(f"   Shape: {df.shape}")
print(f"   Label distribution:\n{df['label'].value_counts()}")
print("3. Data Loading: PASSED")

# Step 2: Text Preprocessing & TF-IDF
def clean_text(text):
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["cleaned_text"] = df["text"].apply(clean_text)
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df["cleaned_text"])
y = df["label"].map({"ham": 0, "spam": 1})
print(f"   Vocabulary size: {X.shape[1]}")
print("4. Text Preprocessing & Vectorization: PASSED")

# Step 3: Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("5. Train/Test Split: PASSED")

# Step 4: Model Training
nb_classifier = MultinomialNB()
nb_classifier.fit(X_train, y_train)
print("6. Model Training (Naive Bayes): PASSED")

# Step 5: Model Evaluation
y_pred = nb_classifier.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
print(f"   Accuracy:  {accuracy * 100:.2f}%")
print(f"   Precision: {precision * 100:.2f}%")
print(f"   Recall:    {recall * 100:.2f}%")
print(f"   F1-Score:  {f1 * 100:.2f}%")
print("7. Model Evaluation Metrics: PASSED")

# Step 6: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 5.5))
sns.heatmap(
    cm, 
    annot=True, 
    fmt="d", 
    cmap="Blues", 
    xticklabels=["Predicted Ham", "Predicted Spam"], 
    yticklabels=["Actual Ham", "Actual Spam"],
    cbar=False,
    annot_kws={"size": 16, "weight": "bold"}
)
plt.title("Confusion Matrix Heatmap", fontsize=16, fontweight="bold", pad=15)
plt.ylabel("True Class", fontsize=13)
plt.xlabel("Predicted Class", fontsize=13)
plt.tight_layout()
plt.savefig("Task4_ML/confusion_matrix.png", dpi=300)
plt.close()
print("8. Confusion Matrix Visualization Saving: PASSED")

# Step 7: Custom Testing
custom_emails = [
    "Hello, please review the attach agenda for our next project review. Let me know if you want to add any topics.",
    "Get pre-approved for an instant cash loan today with 0% interest rate for the first month! Click this link to apply.",
    "Hey there! It was great catching up yesterday. Let me know when you are free for coffee again.",
    "URGENT: Suspicious login detected from your Amazon account. Reset your password immediately at our secure portal!",
    "Dear intern, please submit your mid-term project report to the dashboard by Friday. Keep up the excellent work!"
]

print("9. Custom Examples Prediction Results:")
for i, email in enumerate(custom_emails, 1):
    cleaned = clean_text(email)
    vectorized = vectorizer.transform([cleaned])
    pred_code = nb_classifier.predict(vectorized)[0]
    label = "SPAM" if pred_code == 1 else "HAM"
    probabilities = nb_classifier.predict_proba(vectorized)[0]
    confidence = probabilities[pred_code] * 100
    print(f"   Example #{i}: Predicted={label} (Confidence={confidence:.2f}%)")

print("PIPELINE VERIFICATION COMPLETED SUCCESSFULLY!")
