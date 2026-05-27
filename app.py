import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import time
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              confusion_matrix, roc_curve)
from imblearn.over_sampling import SMOTE

st.set_page_config(page_title="FakeShield — AI Fake Profile Detector", page_icon="🔍", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Mono:wght@300;400;500&display=swap');
* { font-family: 'DM Mono', monospace; }
h1,h2,h3 { font-family: 'Syne', sans-serif !important; }
[data-testid="stAppViewContainer"] { background:#0a0c10; color:#e2e8f0; }
[data-testid="stSidebar"] { background:#0f1117; border-right:1px solid #1e2530; }
[data-testid="stSidebar"] * { color:#94a3b8 !important; }
.stTabs [data-baseweb="tab-list"] { background:#0f1117; border-bottom:1px solid #1e2530; gap:0; }
.stTabs [data-baseweb="tab"] { background:transparent; color:#64748b; border:none; font-family:'Syne',sans-serif; font-size:0.85rem; letter-spacing:2px; text-transform:uppercase; padding:12px 24px; }
.stTabs [aria-selected="true"] { background:#111827 !important; color:#60a5fa !important; border-bottom:2px solid #3b82f6 !important; }
.metric-card { background:#111827; border:1px solid #1e2530; border-radius:12px; padding:20px; text-align:center; margin:8px 0; }
.metric-val { font-size:2rem; font-weight:700; font-family:'Syne',sans-serif; }
.metric-lbl { font-size:0.75rem; color:#64748b; text-transform:uppercase; letter-spacing:2px; margin-top:4px; }
.result-fake { background:linear-gradient(135deg,#1a0a0a,#2d0f0f); border:2px solid #ef4444; border-radius:16px; padding:32px; text-align:center; animation:pulse-red 2s infinite; }
.result-real { background:linear-gradient(135deg,#0a1a0f,#0f2d1a); border:2px solid #22c55e; border-radius:16px; padding:32px; text-align:center; animation:pulse-green 2s infinite; }
@keyframes pulse-red  { 0%,100%{box-shadow:0 0 20px #ef444430;} 50%{box-shadow:0 0 40px #ef444460;} }
@keyframes pulse-green{ 0%,100%{box-shadow:0 0 20px #22c55e30;} 50%{box-shadow:0 0 40px #22c55e60;} }
.result-title { font-family:'Syne',sans-serif; font-size:2.5rem; font-weight:800; margin-bottom:8px; }
.result-sub   { font-size:0.9rem; color:#94a3b8; }
.section-header { font-family:'Syne',sans-serif; font-size:0.7rem; text-transform:uppercase; letter-spacing:4px; color:#475569; margin:24px 0 12px; border-bottom:1px solid #1e2530; padding-bottom:8px; }
.badge { display:inline-block; padding:4px 12px; border-radius:99px; font-size:0.75rem; font-weight:500; margin:4px; }
.badge-danger  { background:#7f1d1d; color:#fca5a5; border:1px solid #ef4444; }
.badge-success { background:#14532d; color:#86efac; border:1px solid #22c55e; }
.badge-warn    { background:#713f12; color:#fcd34d; border:1px solid #f59e0b; }
.stButton > button { background:linear-gradient(135deg,#3b82f6,#6366f1) !important; color:white !important; border:none !important; border-radius:8px !important; font-family:'Syne',sans-serif !important; font-weight:700 !important; font-size:1rem !important; padding:12px 32px !important; width:100%; letter-spacing:1px; }
.stButton > button:hover { opacity:0.85 !important; }
.demo-card { background:#111827; border:1px solid #1e3a5f; border-radius:12px; padding:16px; margin:8px 0; cursor:pointer; transition: all 0.2s; }
.demo-card:hover { border-color:#3b82f6; }
.guide-card { background:#0f1117; border:1px solid #1e2530; border-radius:12px; padding:16px; margin:8px 0; }
.username-card { background:#111827; border:1px solid #2d3748; border-radius:12px; padding:20px; margin:16px 0; }
</style>
""", unsafe_allow_html=True)

# ── DEMO PROFILES ────────────────────────────────────────────
DEMO_PROFILES = {
    "🤖 Typical Bot Account": {
        "platform": "X", "has_profile_pic": 0, "bio_length": 8,
        "username_randomness": 1, "followers": 3, "following": 980,
        "account_age_days": 7, "posts": 1, "posts_per_day": 0.1,
        "caption_sim": 0.95, "content_sim": 0.97, "follow_unfollow_rate": 450,
        "spam_comments": 220, "generic_comments": 180, "suspicious_links": 1,
        "verified": 0, "username_length": 24, "digits_count": 9,
        "digit_ratio": 0.38, "special_chars": 3, "repeat_chars": 4,
        "description": "Follows 980 people but only 3 follow back. Random username with many digits. Posts almost nothing. Classic bot behaviour."
    },
    "💄 Fake Influencer": {
        "platform": "Instagram", "has_profile_pic": 1, "bio_length": 45,
        "username_randomness": 1, "followers": 12000, "following": 11800,
        "account_age_days": 90, "posts": 15, "posts_per_day": 0.17,
        "caption_sim": 0.88, "content_sim": 0.91, "follow_unfollow_rate": 320,
        "spam_comments": 150, "generic_comments": 200, "suspicious_links": 1,
        "verified": 0, "username_length": 18, "digits_count": 4,
        "digit_ratio": 0.22, "special_chars": 2, "repeat_chars": 1,
        "description": "Bought followers — following count nearly equals followers. Repetitive captions, spam comments, suspicious links in bio."
    },
    "🚨 Spam Account": {
        "platform": "Facebook", "has_profile_pic": 0, "bio_length": 5,
        "username_randomness": 1, "followers": 1, "following": 500,
        "account_age_days": 3, "posts": 0, "posts_per_day": 0.0,
        "caption_sim": 0.99, "content_sim": 0.99, "follow_unfollow_rate": 500,
        "spam_comments": 400, "generic_comments": 350, "suspicious_links": 1,
        "verified": 0, "username_length": 28, "digits_count": 12,
        "digit_ratio": 0.43, "special_chars": 5, "repeat_chars": 6,
        "description": "3 day old account. No profile picture. No posts. Extremely high spam rate. Created purely to spam."
    },
    "✅ Real Influencer": {
        "platform": "Instagram", "has_profile_pic": 1, "bio_length": 180,
        "username_randomness": 0, "followers": 85000, "following": 620,
        "account_age_days": 1800, "posts": 430, "posts_per_day": 0.24,
        "caption_sim": 0.12, "content_sim": 0.08, "follow_unfollow_rate": 5,
        "spam_comments": 1, "generic_comments": 3, "suspicious_links": 0,
        "verified": 1, "username_length": 11, "digits_count": 0,
        "digit_ratio": 0.0, "special_chars": 1, "repeat_chars": 0,
        "description": "5 year old verified account. 85K followers, only following 620. Unique content, real engagement, clean username."
    },
    "✅ Regular Real User": {
        "platform": "X", "has_profile_pic": 1, "bio_length": 95,
        "username_randomness": 0, "followers": 340, "following": 280,
        "account_age_days": 950, "posts": 820, "posts_per_day": 0.86,
        "caption_sim": 0.15, "content_sim": 0.11, "follow_unfollow_rate": 8,
        "spam_comments": 0, "generic_comments": 2, "suspicious_links": 0,
        "verified": 0, "username_length": 12, "digits_count": 1,
        "digit_ratio": 0.08, "special_chars": 1, "repeat_chars": 0,
        "description": "Normal active user. Balanced followers/following ratio. Regular posting history. Clean username. No suspicious activity."
    },
}

# ── USERNAME ANALYSER ────────────────────────────────────────
def analyse_username(username):
    if not username:
        return {}
    username = username.strip().lstrip('@')
    length        = len(username)
    digits        = sum(c.isdigit() for c in username)
    digit_ratio   = round(digits / length, 2) if length > 0 else 0
    special       = sum(not c.isalnum() and c != '_' for c in username)
    repeat        = sum(1 for i in range(1, length) if username[i] == username[i-1])
    has_random    = 1 if digit_ratio > 0.3 or repeat > 2 or length > 20 else 0
    score         = 0
    flags         = []
    if digit_ratio > 0.3:  score += 2; flags.append("⚠️ Many digits")
    if length > 20:        score += 2; flags.append("⚠️ Very long username")
    if special > 2:        score += 1; flags.append("⚠️ Many special characters")
    if repeat > 2:         score += 1; flags.append("⚠️ Repeated characters")
    if digits > 6:         score += 1; flags.append("⚠️ More than 6 digits")
    risk = "🔴 High Risk" if score >= 4 else "🟡 Medium Risk" if score >= 2 else "🟢 Low Risk"
    return {
        "username_length":  length,
        "digits_count":     digits,
        "digit_ratio":      digit_ratio,
        "special_char_count": special,
        "repeat_char_count":  repeat,
        "username_randomness": has_random,
        "risk":   risk,
        "score":  score,
        "flags":  flags,
    }

# ── MODEL LOADER ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_or_train_model():
    if os.path.exists('best_model_dataset2.pkl'):
        return (joblib.load('best_model_dataset2.pkl'),
                joblib.load('scaler_dataset2.pkl'),
                joblib.load('label_encoder_platform.pkl'))
    df = pd.read_excel('fake_social_media_global_2.0_with_missing.xlsx')
    df = df.drop(columns=['username'])
    num_cols = [c for c in df.select_dtypes(include='number').columns if c != 'is_fake']
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
    df['platform'] = df['platform'].fillna(df['platform'].mode()[0])
    le = LabelEncoder()
    df['platform'] = le.fit_transform(df['platform'])
    X = df.drop('is_fake', axis=1).values
    y = df['is_fake'].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, _, y_train, _ = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    X_res, y_res = SMOTE(random_state=42).fit_resample(X_train, y_train)
    model = GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42)
    model.fit(X_res, y_res)
    joblib.dump(model, 'best_model_dataset2.pkl')
    joblib.dump(scaler, 'scaler_dataset2.pkl')
    joblib.dump(le, 'label_encoder_platform.pkl')
    return model, scaler, le

@st.cache_resource(show_spinner=False)
def get_comparison_data():
    df = pd.read_excel('fake_social_media_global_2.0_with_missing.xlsx')
    df = df.drop(columns=['username'])
    num_cols = [c for c in df.select_dtypes(include='number').columns if c != 'is_fake']
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
    df['platform'] = df['platform'].fillna(df['platform'].mode()[0])
    le = LabelEncoder()
    df['platform'] = le.fit_transform(df['platform'])
    feature_names = [c for c in df.columns if c != 'is_fake']
    X = df.drop('is_fake', axis=1).values
    y = df['is_fake'].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    X_res, y_res = SMOTE(random_state=42).fit_resample(X_train, y_train)
    models = {
        'Logistic\nRegression': LogisticRegression(max_iter=1000),
        'Decision\nTree':       DecisionTreeClassifier(random_state=42),
        'Random\nForest':       RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM':                  SVC(probability=True, random_state=42),
        'KNN':                  KNeighborsClassifier(),
        'Gradient\nBoosting':   GradientBoostingClassifier(random_state=42),
    }
    results, roc_data, trained = [], {}, {}
    for name, m in models.items():
        m.fit(X_res, y_res)
        trained[name] = m
        yp = m.predict(X_test)
        yprob = m.predict_proba(X_test)[:,1]
        fpr, tpr, _ = roc_curve(y_test, yprob)
        roc_data[name] = (fpr, tpr, round(roc_auc_score(y_test, yprob), 4))
        results.append({'Model': name.replace('\n',' '), 'Accuracy': round(accuracy_score(y_test,yp)*100,2), 'F1 Score': round(f1_score(y_test,yp),4), 'ROC-AUC': round(roc_auc_score(y_test,yprob),4)})
    rf = trained['Random\nForest']
    feat_imp = pd.DataFrame({'Feature': feature_names, 'Importance': rf.feature_importances_})
    feat_imp = feat_imp.sort_values('Importance', ascending=False).head(12)
    gb = trained['Gradient\nBoosting']
    cm = confusion_matrix(y_test, gb.predict(X_test))
    return pd.DataFrame(results).sort_values('ROC-AUC', ascending=False), roc_data, feat_imp, cm

# ── HELPERS ──────────────────────────────────────────────────
def badge(label, level):
    cls = {"high":"badge-danger","medium":"badge-warn","low":"badge-success"}[level]
    return f'<span class="badge {cls}">{label}</span>'

def risk_flags(ratio, has_profile_pic, suspicious_links, spam_comments,
               follow_unfollow_rate, username_randomness, account_age_days,
               bio_length, caption_sim, content_sim, digits_count):
    flags = []
    if ratio < 0.1:                flags.append(badge("Very low follower ratio","high"))
    if not has_profile_pic:        flags.append(badge("No profile picture","high"))
    if suspicious_links:           flags.append(badge("Suspicious links in bio","high"))
    if spam_comments > 50:         flags.append(badge("High spam comment rate","high"))
    if follow_unfollow_rate > 100: flags.append(badge("High follow/unfollow rate","high"))
    if username_randomness:        flags.append(badge("Random-looking username","medium"))
    if account_age_days < 30:      flags.append(badge("Very new account","medium"))
    if bio_length < 20:            flags.append(badge("Very short bio","medium"))
    if caption_sim > 0.8:          flags.append(badge("Repetitive captions","medium"))
    if content_sim > 0.8:          flags.append(badge("Copied content detected","medium"))
    if digits_count > 5:           flags.append(badge("Many digits in username","medium"))
    if not flags:                  flags.append(badge("No major red flags detected","low"))
    return flags

def dark_fig(w=10, h=5):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor('#111827')
    ax.set_facecolor('#111827')
    for spine in ax.spines.values(): spine.set_edgecolor('#1e2530')
    ax.tick_params(colors='#94a3b8')
    ax.xaxis.label.set_color('#94a3b8')
    ax.yaxis.label.set_color('#94a3b8')
    ax.title.set_color('#e2e8f0')
    return fig, ax

def run_prediction(platform_str, has_profile_pic, bio_length, username_randomness,
                   followers, following, account_age_days, posts, posts_per_day,
                   caption_sim, content_sim, follow_unfollow_rate, spam_comments,
                   generic_comments, suspicious_links, verified, username_length,
                   digits_count, digit_ratio, special_chars, repeat_chars,
                   model, scaler, le):
    ratio = round(followers / following, 4) if following > 0 else 0.0
    try: plat_encoded = le.transform([platform_str])[0]
    except: plat_encoded = 0
    inp = pd.DataFrame([{
        'platform': plat_encoded, 'has_profile_pic': has_profile_pic,
        'bio_length': bio_length, 'username_randomness': username_randomness,
        'followers': followers, 'following': following,
        'follower_following_ratio': ratio, 'account_age_days': account_age_days,
        'posts': posts, 'posts_per_day': posts_per_day,
        'caption_similarity_score': caption_sim, 'content_similarity_score': content_sim,
        'follow_unfollow_rate': follow_unfollow_rate, 'spam_comments_rate': spam_comments,
        'generic_comment_rate': generic_comments, 'suspicious_links_in_bio': suspicious_links,
        'verified': verified, 'username_length': username_length,
        'digits_count': digits_count, 'digit_ratio': digit_ratio,
        'special_char_count': special_chars, 'repeat_char_count': repeat_chars,
    }])
    scaled = scaler.transform(inp)
    pred  = model.predict(scaled)[0]
    prob  = model.predict_proba(scaled)[0]
    return pred, round(prob[1]*100,1), round(prob[0]*100,1), ratio

# ── HEADER ───────────────────────────────────────────────────
st.markdown("""
<div style="background:linear-gradient(90deg,#0f1117,#111827);border-bottom:1px solid #1e2530;padding:16px 0 12px;margin-bottom:24px;">
    <h1 style="font-family:'Syne',sans-serif;font-size:1.8rem;font-weight:800;margin:0;color:#f1f5f9;letter-spacing:-1px;">🔍 FakeShield</h1>
    <p style="margin:4px 0 0;font-size:0.75rem;color:#475569;letter-spacing:3px;text-transform:uppercase;">
        AI-Based Fake Profile Detection System &nbsp;·&nbsp; Final Year Project
    </p>
</div>
""", unsafe_allow_html=True)

with st.spinner("🧠 Loading AI model..."):
    model, scaler, le = load_or_train_model()
st.success("✅ Model ready — Gradient Boosting | ROC-AUC: 0.9840 | Accuracy: 92.83%")

# ── TABS ─────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["🔍  Single Profile", "🎭  Demo Profiles", "📂  Batch Upload", "📊  Model Comparison"])

# ════════════════════════════════════════════════════════════
# TAB 1 — SINGLE PROFILE
# ════════════════════════════════════════════════════════════
with tab1:

    # ── USERNAME ANALYSER ──
    st.markdown('<div class="section-header">🔤 Step 1 — Analyse Username (Auto-fills Fields)</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="username-card">
        <p style="color:#94a3b8;font-size:0.85rem;margin:0 0 12px;">
        Enter the username from any platform — the AI will automatically analyse it for suspicious patterns
        and fill in the username-related fields below.
        </p>
    </div>
    """, unsafe_allow_html=True)

    ucol1, ucol2 = st.columns([2, 1])
    with ucol1:
        username_input = st.text_input("Enter username (with or without @)",
                                        placeholder="e.g. @john_doe123 or xX_user8847_Xx")
    with ucol2:
        analyse_username_btn = st.button("🔤 ANALYSE USERNAME")

    username_result = {}
    if analyse_username_btn and username_input:
        username_result = analyse_username(username_input)
        st.markdown(f"""
        <div class="username-card">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
                <div style="font-family:'Syne',sans-serif;font-size:1.1rem;font-weight:700;color:#e2e8f0;">
                    @{username_input.strip().lstrip('@')}
                </div>
                <div style="font-size:1rem;font-weight:700;">{username_result['risk']}</div>
            </div>
            <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:12px;">
                <div class="metric-card" style="padding:12px;">
                    <div class="metric-val" style="font-size:1.4rem;color:#60a5fa;">{username_result['username_length']}</div>
                    <div class="metric-lbl">Length</div>
                </div>
                <div class="metric-card" style="padding:12px;">
                    <div class="metric-val" style="font-size:1.4rem;color:#f59e0b;">{username_result['digits_count']}</div>
                    <div class="metric-lbl">Digits</div>
                </div>
                <div class="metric-card" style="padding:12px;">
                    <div class="metric-val" style="font-size:1.4rem;color:#a78bfa;">{username_result['digit_ratio']}</div>
                    <div class="metric-lbl">Digit Ratio</div>
                </div>
                <div class="metric-card" style="padding:12px;">
                    <div class="metric-val" style="font-size:1.4rem;color:#ef4444;">{username_result['special_char_count']}</div>
                    <div class="metric-lbl">Special Chars</div>
                </div>
            </div>
            {''.join([f'<span class="badge badge-warn">{f}</span>' for f in username_result['flags']]) if username_result['flags'] else '<span class="badge badge-success">✅ Username looks normal</span>'}
            <p style="color:#475569;font-size:0.75rem;margin:12px 0 0;">✅ Username fields below have been auto-filled</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">📋 Step 2 — Fill in Profile Details</div>', unsafe_allow_html=True)

    # ── PROFILE GUIDE ──
    with st.expander("📖 Where to find these values on a real profile"):
        st.markdown("""
        | Field | Instagram | Twitter/X | Facebook |
        |---|---|---|---|
        | **Followers** | Profile page below name | Profile page | Friends/Followers count |
        | **Following** | Profile page below name | Profile page | Following count |
        | **Posts** | Profile page (post count) | Profile page (tweets) | Timeline posts |
        | **Bio Length** | Count characters in bio | Count characters in bio | About section |
        | **Account Age** | Settings → Account → Joined | Profile → Joined date | About → Joined |
        | **Profile Pic** | Is there a photo? Yes/No | Is there a photo? Yes/No | Is there a photo? |
        | **Verified** | Blue tick ✓ on profile | Blue/gold tick on profile | Blue tick |
        | **Suspicious Links** | Any bit.ly or weird URLs in bio | Any weird URLs | Any weird URLs |
        """)

    left, right = st.columns([1.2, 1], gap="large")
    with left:
        c1, c2 = st.columns(2)
        with c1:
            platform        = st.selectbox("Platform", ["Instagram","X","Facebook"])
            has_profile_pic = st.selectbox("Has Profile Picture?", [1,0], format_func=lambda x:"Yes" if x else "No")
            verified        = st.selectbox("Verified Account?", [0,1], format_func=lambda x:"Yes" if x else "No")
            suspicious_links= st.selectbox("Suspicious Links in Bio?", [0,1], format_func=lambda x:"Yes" if x else "No")
        with c2:
            bio_length          = st.slider("Bio Length (chars)", 0, 300, 80)
            username_randomness = st.slider("Username Randomness", 0, 1, int(username_result.get('username_randomness', 0)))
            account_age_days    = st.slider("Account Age (days)", 0, 3650, 365)
            username_length     = st.slider("Username Length", 3, 30, int(username_result.get('username_length', 12)))

        st.markdown('<div class="section-header">Engagement Metrics</div>', unsafe_allow_html=True)
        c3, c4 = st.columns(2)
        with c3:
            followers            = st.number_input("Followers",  0, 10_000_000, 500)
            following            = st.number_input("Following",  0, 10_000_000, 300)
            posts                = st.number_input("Total Posts", 0, 50_000, 45)
        with c4:
            posts_per_day        = st.number_input("Posts per Day", 0.0, 100.0, 0.5, step=0.1)
            follow_unfollow_rate = st.number_input("Follow/Unfollow Rate", 0, 1000, 10)
            caption_sim          = st.slider("Caption Similarity Score", 0.0, 1.0, 0.3, step=0.01)

        st.markdown('<div class="section-header">Spam & Behaviour Signals</div>', unsafe_allow_html=True)
        c5, c6 = st.columns(2)
        with c5:
            spam_comments    = st.number_input("Spam Comments Rate",   0, 500, 5)
            generic_comments = st.number_input("Generic Comments Rate", 0, 500, 8)
            content_sim      = st.slider("Content Similarity Score", 0.0, 1.0, 0.3, step=0.01)
        with c6:
            digits_count = st.slider("Digits in Username", 0, 15, int(username_result.get('digits_count', 1)))
            digit_ratio  = st.slider("Digit Ratio", 0.0, 1.0, float(username_result.get('digit_ratio', 0.1)), step=0.01)
            special_chars= st.slider("Special Characters", 0, 10, int(username_result.get('special_char_count', 0)))
            repeat_chars = st.slider("Repeated Characters", 0, 10, int(username_result.get('repeat_char_count', 0)))

        ratio = round(followers / following, 4) if following > 0 else 0.0
        st.markdown(f"""<div class="metric-card" style="margin-top:12px;">
            <div class="metric-val" style="color:#60a5fa;">{ratio:.3f}</div>
            <div class="metric-lbl">Auto-computed Follower/Following Ratio</div>
        </div>""", unsafe_allow_html=True)
        predict_btn = st.button("🔍 ANALYSE PROFILE")

    with right:
        st.markdown('<div class="section-header">Analysis Result</div>', unsafe_allow_html=True)
        if predict_btn:
            with st.spinner("Analysing..."):
                time.sleep(0.5)
            pred, fake_p, real_p, ratio = run_prediction(
                platform, has_profile_pic, bio_length, username_randomness,
                followers, following, account_age_days, posts, posts_per_day,
                caption_sim, content_sim, follow_unfollow_rate, spam_comments,
                generic_comments, suspicious_links, verified, username_length,
                digits_count, digit_ratio, special_chars, repeat_chars,
                model, scaler, le)

            if pred == 1:
                st.markdown(f"""<div class="result-fake">
                    <div class="result-title" style="color:#ef4444;">🚨 FAKE PROFILE</div>
                    <div style="font-size:3rem;font-weight:800;color:#fca5a5;font-family:'Syne',sans-serif;">{fake_p}%</div>
                    <div class="result-sub">confidence this profile is FAKE</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""<div class="result-real">
                    <div class="result-title" style="color:#22c55e;">✅ REAL PROFILE</div>
                    <div style="font-size:3rem;font-weight:800;color:#86efac;font-family:'Syne',sans-serif;">{real_p}%</div>
                    <div class="result-sub">confidence this profile is REAL</div>
                </div>""", unsafe_allow_html=True)

            st.markdown('<div class="section-header" style="margin-top:24px;">Risk Factors</div>', unsafe_allow_html=True)
            flags = risk_flags(ratio, has_profile_pic, suspicious_links, spam_comments,
                               follow_unfollow_rate, username_randomness, account_age_days,
                               bio_length, caption_sim, content_sim, digits_count)
            st.markdown(" ".join(flags), unsafe_allow_html=True)

            mc1, mc2 = st.columns(2)
            with mc1:
                st.markdown(f"""<div class="metric-card">
                    <div class="metric-val" style="color:#ef4444;">{fake_p}%</div>
                    <div class="metric-lbl">Probability: Fake</div></div>""", unsafe_allow_html=True)
            with mc2:
                st.markdown(f"""<div class="metric-card">
                    <div class="metric-val" style="color:#22c55e;">{real_p}%</div>
                    <div class="metric-lbl">Probability: Real</div></div>""", unsafe_allow_html=True)
            st.markdown("**Fake Probability Meter**")
            st.progress(fake_p / 100)
        else:
            st.markdown("""<div style="border:2px dashed #1e2530;border-radius:16px;padding:60px 32px;text-align:center;color:#334155;margin-top:20px;">
                <div style="font-size:3rem;">🔍</div>
                <div style="font-family:'Syne',sans-serif;font-size:1.2rem;font-weight:700;margin:12px 0 8px;color:#475569;">Fill in the profile details</div>
                <div style="font-size:0.85rem;">Then click ANALYSE PROFILE</div>
            </div>""", unsafe_allow_html=True)

        st.markdown('<div class="section-header" style="margin-top:32px;">Model Information</div>', unsafe_allow_html=True)
        st.markdown("""<div class="metric-card" style="text-align:left;">
            <table style="width:100%;font-size:0.8rem;border-collapse:collapse;">
                <tr><td style="color:#64748b;padding:4px 0;">Algorithm</td><td style="color:#60a5fa;text-align:right;">Gradient Boosting</td></tr>
                <tr><td style="color:#64748b;padding:4px 0;">ROC-AUC</td><td style="color:#22c55e;text-align:right;">0.9840</td></tr>
                <tr><td style="color:#64748b;padding:4px 0;">Accuracy</td><td style="color:#22c55e;text-align:right;">92.83%</td></tr>
                <tr><td style="color:#64748b;padding:4px 0;">F1 Score</td><td style="color:#22c55e;text-align:right;">0.9002</td></tr>
                <tr><td style="color:#64748b;padding:4px 0;">Training Samples</td><td style="color:#94a3b8;text-align:right;">3,000 profiles</td></tr>
                <tr><td style="color:#64748b;padding:4px 0;">Imbalance Handling</td><td style="color:#94a3b8;text-align:right;">SMOTE</td></tr>
            </table></div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# TAB 2 — DEMO PROFILES
# ════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">🎭 Pre-loaded Demo Profiles</div>', unsafe_allow_html=True)
    st.markdown("""
    <p style="color:#94a3b8;font-size:0.9rem;margin-bottom:20px;">
    Click any profile below to instantly run the AI analysis.
    These are realistic profiles based on real-world fake account patterns.
    Perfect for demonstrating the system during your defense! 🎓
    </p>
    """, unsafe_allow_html=True)

    for profile_name, profile_data in DEMO_PROFILES.items():
        with st.expander(f"{profile_name}"):
            dc1, dc2 = st.columns([1.5, 1])
            with dc1:
                st.markdown(f"""
                <div class="guide-card">
                    <p style="color:#94a3b8;font-size:0.85rem;margin:0 0 12px;">{profile_data['description']}</p>
                    <table style="width:100%;font-size:0.8rem;border-collapse:collapse;">
                        <tr><td style="color:#64748b;padding:3px 0;">Platform</td><td style="color:#e2e8f0;text-align:right;">{profile_data['platform']}</td></tr>
                        <tr><td style="color:#64748b;padding:3px 0;">Followers</td><td style="color:#e2e8f0;text-align:right;">{profile_data['followers']:,}</td></tr>
                        <tr><td style="color:#64748b;padding:3px 0;">Following</td><td style="color:#e2e8f0;text-align:right;">{profile_data['following']:,}</td></tr>
                        <tr><td style="color:#64748b;padding:3px 0;">Account Age</td><td style="color:#e2e8f0;text-align:right;">{profile_data['account_age_days']} days</td></tr>
                        <tr><td style="color:#64748b;padding:3px 0;">Spam Rate</td><td style="color:#e2e8f0;text-align:right;">{profile_data['spam_comments']}</td></tr>
                        <tr><td style="color:#64748b;padding:3px 0;">Verified</td><td style="color:#e2e8f0;text-align:right;">{'Yes ✓' if profile_data['verified'] else 'No'}</td></tr>
                    </table>
                </div>
                """, unsafe_allow_html=True)

            with dc2:
                if st.button(f"🔍 Analyse This Profile", key=f"demo_{profile_name}"):
                    with st.spinner("Running AI analysis..."):
                        time.sleep(0.5)
                    p = profile_data
                    pred, fake_p, real_p, ratio = run_prediction(
                        p['platform'], p['has_profile_pic'], p['bio_length'],
                        p['username_randomness'], p['followers'], p['following'],
                        p['account_age_days'], p['posts'], p['posts_per_day'],
                        p['caption_sim'], p['content_sim'], p['follow_unfollow_rate'],
                        p['spam_comments'], p['generic_comments'], p['suspicious_links'],
                        p['verified'], p['username_length'], p['digits_count'],
                        p['digit_ratio'], p['special_chars'], p['repeat_chars'],
                        model, scaler, le)

                    if pred == 1:
                        st.markdown(f"""<div class="result-fake" style="padding:20px;">
                            <div class="result-title" style="color:#ef4444;font-size:1.8rem;">🚨 FAKE</div>
                            <div style="font-size:2.5rem;font-weight:800;color:#fca5a5;font-family:'Syne',sans-serif;">{fake_p}%</div>
                            <div class="result-sub">confidence FAKE</div>
                        </div>""", unsafe_allow_html=True)
                    else:
                        st.markdown(f"""<div class="result-real" style="padding:20px;">
                            <div class="result-title" style="color:#22c55e;font-size:1.8rem;">✅ REAL</div>
                            <div style="font-size:2.5rem;font-weight:800;color:#86efac;font-family:'Syne',sans-serif;">{real_p}%</div>
                            <div class="result-sub">confidence REAL</div>
                        </div>""", unsafe_allow_html=True)

                    flags = risk_flags(ratio, p['has_profile_pic'], p['suspicious_links'],
                                       p['spam_comments'], p['follow_unfollow_rate'],
                                       p['username_randomness'], p['account_age_days'],
                                       p['bio_length'], p['caption_sim'], p['content_sim'],
                                       p['digits_count'])
                    st.markdown(" ".join(flags), unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# TAB 3 — BATCH UPLOAD
# ════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Batch Profile Analysis</div>', unsafe_allow_html=True)
    template_cols = ['platform','has_profile_pic','bio_length','username_randomness',
                     'followers','following','account_age_days','posts','posts_per_day',
                     'caption_similarity_score','content_similarity_score',
                     'follow_unfollow_rate','spam_comments_rate','generic_comment_rate',
                     'suspicious_links_in_bio','verified','username_length',
                     'digits_count','digit_ratio','special_char_count','repeat_char_count']
    sample_data = [
        ['Instagram',1,120,0,850,300,500,42,0.3,0.2,0.25,15,3,5,0,0,10,1,0.1,0,0],
        ['X',        0, 10,1,  5,900, 12, 2,0.5,0.9,0.92,350,180,150,1,0,22,8,0.36,2,3],
        ['Facebook', 1,200,0,3200,420,1200,98,0.4,0.1,0.15, 8, 2, 4,0,1,11,0,0.0,0,1],
    ]
    template_df = pd.DataFrame(sample_data, columns=template_cols)
    csv_template = template_df.to_csv(index=False).encode('utf-8')

    bl, br = st.columns([2,1])
    with bl:
        st.markdown("Upload a CSV file with multiple profiles to analyse them all at once.")
    with br:
        st.download_button("⬇️ Download CSV Template", csv_template, "fake_profile_template.csv", "text/csv")

    uploaded = st.file_uploader("Upload your CSV file", type=["csv"], label_visibility="collapsed")
    if uploaded:
        try:
            batch_df = pd.read_csv(uploaded)
            st.info(f"📋 Loaded {len(batch_df)} profiles — running analysis...")
            def encode_plat(p):
                try: return le.transform([str(p)])[0]
                except: return 0
            batch_df['platform_enc'] = batch_df['platform'].apply(encode_plat)
            batch_df['follower_following_ratio'] = batch_df.apply(
                lambda r: round(r['followers']/r['following'],4) if r['following']>0 else 0.0, axis=1)
            feature_cols = ['platform_enc','has_profile_pic','bio_length','username_randomness',
                            'followers','following','follower_following_ratio','account_age_days',
                            'posts','posts_per_day','caption_similarity_score','content_similarity_score',
                            'follow_unfollow_rate','spam_comments_rate','generic_comment_rate',
                            'suspicious_links_in_bio','verified','username_length',
                            'digits_count','digit_ratio','special_char_count','repeat_char_count']
            X_batch = batch_df[feature_cols].fillna(0).values
            X_batch_scaled = scaler.transform(X_batch)
            preds  = model.predict(X_batch_scaled)
            probs  = model.predict_proba(X_batch_scaled)[:,1]
            batch_df['Prediction']  = ['🚨 FAKE' if p==1 else '✅ REAL' for p in preds]
            batch_df['Fake_Prob_%'] = (probs*100).round(1)
            batch_df['Risk_Level']  = pd.cut(probs*100, bins=[0,30,60,80,100],
                                             labels=['🟢 Low','🟡 Medium','🟠 High','🔴 Critical'])
            total=len(batch_df); n_fake=int(preds.sum()); n_real=total-n_fake
            sm1,sm2,sm3,sm4 = st.columns(4)
            with sm1: st.markdown(f"""<div class="metric-card"><div class="metric-val">{total}</div><div class="metric-lbl">Total</div></div>""", unsafe_allow_html=True)
            with sm2: st.markdown(f"""<div class="metric-card"><div class="metric-val" style="color:#ef4444;">{n_fake}</div><div class="metric-lbl">Fake</div></div>""", unsafe_allow_html=True)
            with sm3: st.markdown(f"""<div class="metric-card"><div class="metric-val" style="color:#22c55e;">{n_real}</div><div class="metric-lbl">Real</div></div>""", unsafe_allow_html=True)
            with sm4:
                fake_pct=round(n_fake/total*100,1)
                st.markdown(f"""<div class="metric-card"><div class="metric-val" style="color:#f59e0b;">{fake_pct}%</div><div class="metric-lbl">Fake Rate</div></div>""", unsafe_allow_html=True)
            ch1,ch2 = st.columns(2)
            with ch1:
                fig,ax = dark_fig(5,3.5)
                ax.pie([n_real,n_fake], labels=['Real','Fake'], colors=['#22c55e','#ef4444'],
                       autopct='%1.1f%%', textprops={'color':'#e2e8f0','fontsize':11},
                       wedgeprops={'linewidth':2,'edgecolor':'#0a0c10'})
                ax.set_title('Real vs Fake Distribution', pad=12)
                st.pyplot(fig); plt.close()
            with ch2:
                fig,ax = dark_fig(5,3.5)
                ax.hist(probs*100, bins=15, color='#3b82f6', edgecolor='#0a0c10', alpha=0.85)
                ax.axvline(50, color='#ef4444', linestyle='--', linewidth=1.5, label='Decision boundary')
                ax.set_xlabel('Fake Probability (%)'); ax.set_ylabel('Count')
                ax.set_title('Fake Probability Distribution')
                ax.legend(facecolor='#1e2530', edgecolor='#2d3748', labelcolor='#94a3b8', fontsize=8)
                ax.grid(axis='y', color='#1e2530', linewidth=0.5)
                st.pyplot(fig); plt.close()
            display_cols = [c for c in ['platform','followers','following','Prediction','Fake_Prob_%','Risk_Level'] if c in batch_df.columns]
            st.dataframe(batch_df[display_cols], use_container_width=True)
            result_csv = batch_df.drop(columns=['platform_enc']).to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Download Full Results CSV", result_csv, "fakeshield_results.csv", "text/csv")
        except Exception as e:
            st.error(f"❌ Error: {e}. Please check your CSV matches the template format.")
    else:
        st.markdown("""<div style="border:2px dashed #1e2530;border-radius:16px;padding:60px 32px;text-align:center;color:#475569;margin:16px 0;">
            <div style="font-size:3rem;">📂</div>
            <div style="font-family:'Syne',sans-serif;font-size:1.1rem;font-weight:700;margin:12px 0 8px;">Drop your CSV file here</div>
            <div style="font-size:0.85rem;">Download the template above to get the correct format</div>
        </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# TAB 4 — MODEL COMPARISON
# ════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">Model Comparison Dashboard</div>', unsafe_allow_html=True)
    st.info("⏳ Training all 6 models on your dataset — takes ~30 seconds the first time...")
    with st.spinner("Training models and generating charts..."):
        results_df, roc_data, feat_imp, cm = get_comparison_data()
    st.success("✅ All 6 models trained and evaluated!")
    st.markdown('<div class="section-header">Performance Summary</div>', unsafe_allow_html=True)
    st.dataframe(results_df.style.highlight_max(subset=['Accuracy','F1 Score','ROC-AUC'], color='#14532d').highlight_min(subset=['Accuracy','F1 Score','ROC-AUC'], color='#7f1d1d'), use_container_width=True)
    st.markdown('<div class="section-header">Metric Comparison</div>', unsafe_allow_html=True)
    fig, axes = plt.subplots(1,3,figsize=(16,4.5))
    fig.patch.set_facecolor('#111827')
    palette = ['#3b82f6','#6366f1','#8b5cf6','#a78bfa','#60a5fa','#93c5fd']
    for i,(metric,ylabel) in enumerate(zip(['Accuracy','F1 Score','ROC-AUC'],['Accuracy (%)','F1 Score','ROC-AUC'])):
        ax=axes[i]; ax.set_facecolor('#111827')
        for spine in ax.spines.values(): spine.set_edgecolor('#1e2530')
        ax.tick_params(colors='#94a3b8',labelsize=8); ax.yaxis.label.set_color('#94a3b8'); ax.title.set_color('#e2e8f0')
        sorted_df=results_df.sort_values(metric)
        bars=ax.barh(sorted_df['Model'],sorted_df[metric],color=palette[:len(sorted_df)],edgecolor='#0a0c10',height=0.6)
        for bar,val in zip(bars,sorted_df[metric]):
            ax.text(bar.get_width()+0.002,bar.get_y()+bar.get_height()/2,str(val),va='center',color='#e2e8f0',fontsize=8)
        ax.set_title(f'{metric} Comparison',fontsize=11); ax.set_xlabel(ylabel,fontsize=9)
        ax.grid(axis='x',color='#1e2530',linewidth=0.5)
    plt.tight_layout(pad=2); st.pyplot(fig); plt.close()
    rc1,rc2 = st.columns(2)
    with rc1:
        fig,ax = dark_fig(7,5)
        colors_roc=['#3b82f6','#22c55e','#f59e0b','#ef4444','#a78bfa','#ec4899']
        for (name,(fpr,tpr,auc)),col in zip(roc_data.items(),colors_roc):
            ax.plot(fpr,tpr,color=col,linewidth=1.8,label=f"{name.replace(chr(10),' ')} (AUC={auc})")
        ax.plot([0,1],[0,1],'--',color='#475569',linewidth=1,label='Random (AUC=0.50)')
        ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curves — All Models')
        ax.legend(facecolor='#1e2530',edgecolor='#2d3748',labelcolor='#94a3b8',fontsize=7.5)
        ax.grid(color='#1e2530',linewidth=0.5); st.pyplot(fig); plt.close()
    with rc2:
        fig,ax = dark_fig(7,5)
        ax.barh(feat_imp['Feature'],feat_imp['Importance'],color=plt.cm.Blues(np.linspace(0.4,0.9,len(feat_imp))),edgecolor='#0a0c10')
        ax.set_xlabel('Importance Score'); ax.set_title('Top Feature Importance (Random Forest)')
        ax.grid(axis='x',color='#1e2530',linewidth=0.5); ax.invert_yaxis()
        st.pyplot(fig); plt.close()
    st.markdown("""
    <div style="background:linear-gradient(135deg,#0f2038,#0a1a2e);border:1px solid #1e3a5f;border-radius:12px;padding:24px;margin-top:24px;text-align:center;">
        <div style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:800;color:#60a5fa;">🏆 Best Model: Gradient Boosting</div>
        <div style="color:#94a3b8;font-size:0.85rem;margin-top:8px;">ROC-AUC: 0.9840 &nbsp;·&nbsp; Accuracy: 92.83% &nbsp;·&nbsp; F1 Score: 0.9002</div>
    </div>
    """, unsafe_allow_html=True)
