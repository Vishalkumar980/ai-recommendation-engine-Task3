import streamlit as st
import pandas as pd
from src.data_loader import load_content_library
from src.recommendation_sys import RecommendationEngine

# Set high-end platform layout
st.set_page_config(
    page_title="DecodeLabs | AI Recommendation Engine",
    page_icon="🤖",
    layout="wide"
)

# Render Global Modern Interface Styling Definitions
st.markdown("""
    <style>
    .main-header { font-size:40px !important; font-weight: 700; color: #1E3A8A; margin-bottom: 5px; }
    .sub-header { font-size:18px !important; color: #4B5563; margin-bottom: 25px; }
    .metric-card { background-color: #F3F4F6; padding: 15px; border-radius: 10px; border-left: 5px solid #3B82F6; }
    .rec-card { background-color: #FFFFFF; padding: 20px; border-radius: 12px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); margin-bottom: 15px; border-left: 6px solid #10B981; }
    </style>
""", unsafe_allow_html=True)

# Application Heading UI
st.markdown("<div class='main-header'>🤖 Content-Based AI Matchmaking Pipeline</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>DecodeLabs Industrial Training Track — Project 3 (Personalization Milestone)</div>", unsafe_allow_html=True)

# Initialize Engine Instance
@st.cache_resource
def initialize_system():
    library_df = load_content_library()
    engine = RecommendationEngine()
    engine.fit(library_df)
    return engine, library_df

engine, library_df = initialize_system()

# Structural Split UI Layout
col1, col2 = st.columns([1, 2], gap="large")

with col1:
    st.subheader("⚙️ User Profile Input Center")
    st.write("Construct user interest parameters below to see vector mapping in action.")
    
    # Method 1: Explicit Multi-Select Predefined Keywords
    available_tags = sorted(list(set([tag for tags in library_df['Tags'].str.split() for tag in tags])))
    selected_tags = st.multiselect(
        "🏷️ Select Explicit Technical Tags:",
        options=available_tags,
        default=['python', 'algorithms'] if 'python' in available_tags else None
    )
    
    # Method 2: Free Text Natural Language Input Box
    additional_text = st.text_area(
        "📝 Additional Intent / Search Query Description:",
        placeholder="e.g., I want to study deep network layouts, optimize fast algorithms, and build intelligent machine architectures...",
        height=120
    )
    
    # Dynamic Controls
    top_n = st.slider("🎯 Recommendation Cutoff (Top-N List Count):", min_value=1, max_value=5, value=3)
    
    # Consolidate overall input
    compiled_profile_query = " ".join(selected_tags) + " " + additional_text
    
    st.markdown("---")
    st.markdown("### 🧬 Vocabulary Diagnostic Matrix")
    with st.expander("View System Vocabulary Map"):
        st.write(f"Total Unique Vocabulary Coordinates Evaluated: `{len(engine.vectorizer.vocabulary_)}` features.")
        st.json(list(engine.vectorizer.vocabulary_.keys())[:20])

with col2:
    st.subheader("🎯 Real-Time Recommendation Matrix")
    
    if compiled_profile_query.strip() == "":
        st.info("Awaiting structural data profile signatures. Choose tags or write text in the control panel to evaluate output results.")
    else:
        # Generate model recommendation lists
        recommendations = engine.get_recommendations(compiled_profile_query, top_n=top_n)
        
        # Display instant portfolio KPI data metrics
        kpi1, kpi2 = st.columns(2)
        with kpi1:
            st.markdown(f"""
            <div class='metric-card'>
                <small style='color:#6B7280;'>MATCH SELECTION POOL</small><br>
                <b style='font-size:22px; color:#1F2937;'>{len(recommendations)} Matches Found</b>
            </div>
            """, unsafe_allow_html=True)
        with kpi2:
            max_score = f"{recommendations[0]['similarity_score']}%" if recommendations else "0.0%"
            st.markdown(f"""
            <div class='metric-card'>
                <small style='color:#6B7280;'>PEAK COSINE PROXIMITY WEIGHT</small><br>
                <b style='font-size:22px; color:#10B981;'>{max_score} Match Score</b>
            </div>
            """, unsafe_allow_html=True)
            
        st.write("")
        
        if not recommendations:
            st.warning("⚠️ No matching vector signatures identified. Try broadening profile parameters.")
        else:
            # Render structured items
            for item in recommendations:
                st.markdown(f"""
                <div class='rec-card'>
                    <div style='display:flex; justify-content:space-between; align-items:center;'>
                        <span style='font-size:14px; font-weight:bold; color:#3B82F6;'>{item['id']} | {item['category']}</span>
                        <span style='background-color:#E0F2FE; color:#0369A1; padding:4px 10px; border-radius:20px; font-size:13px; font-weight:bold;'>🧠 Match: {item['similarity_score']}%</span>
                    </div>
                    <h3 style='margin-top:5px; margin-bottom:10px; color:#111827;'>{item['title']}</h3>
                    <p style='color:#4B5563; font-size:14px;'>{item['description']}</p>
                    <div style='margin-top:10px;'>
                        <code>{item['tags']}</code>
                    </div>
                </div>
                """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("### 📊 Active Repository Inspection Pool")
st.dataframe(library_df, use_container_width=True)