"""
AI Adoption Roadmap Tool for Streaming Platforms
Main Streamlit Application
"""

import streamlit as st
import pandas as pd
import json
import os
from utils import (
    load_ai_knowledge_base,
    generate_recommendations,
    create_impact_effort_chart,
    create_roadmap_timeline,
    create_cost_benefit_chart
)
from gpt_explanations import get_gpt_explanation, get_implementation_advice, get_roi_analysis
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="AI Adoption Roadmap Tool",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .recommendation-card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 1px solid #e0e0e0;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

DEFAULT_TRAINING_CSV = os.environ.get(
    "TRAINING_CSV_PATH",
    r"C:\Users\ragha\OneDrive\Desktop\BTP - Copy\data_streaming_platforms.csv"
)

AI_LEVELS = ["None", "Basic", "Moderate", "Advanced"]

def main():
    # Header
    st.markdown('<h1 class="main-header">🤖 AI Adoption Roadmap Tool for Streaming Platforms</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Plan and prioritize AI initiatives for your streaming platform</p>', unsafe_allow_html=True)
    
    # Load AI knowledge base
    knowledge_base = load_ai_knowledge_base(training_csv_path=DEFAULT_TRAINING_CSV)
    
    if not knowledge_base:
        st.error("Failed to load AI knowledge base. Please check if ai_use_cases.json exists.")
        return
    
    # Sidebar for input
    with st.sidebar:
        st.markdown("## 🎯 Platform Configuration")
        
        platform_name = st.text_input("Platform Name", value="MyStreamingPlatform")
        
        current_ai_level = st.selectbox(
            "Current AI Adoption Level",
            options=AI_LEVELS,
            index=0
        )
        
        budget = st.number_input(
            "Available Budget ($)",
            min_value=0,
            max_value=5000000000,
            value=100000,
            step=10000
        )
        
        content_types = st.multiselect(
            "Content Types",
            options=[
                "Movies","Series","UGC","Documentary","Live Streaming",
                "Art-house / Curated Cinema","Free Ad-supported (AVOD)",
                "FAST Linear Channels","Horror Niche","Reality TV",
                "Anime Regional Tier","Bollywood Library","South Indian Languages",
                "Independent Films","Cinephile Curated"
            ],
            default=["Movies","Series"]
        )
        
        st.markdown("### 📊 Optional Metrics")
        user_base = st.number_input("User Base (approximate)", min_value=0, value=10000, step=1000)
        
        content_volume = st.selectbox(
            "Content Volume",
            options=["Low (< 1,000 titles)", "Medium (1,000 - 10,000 titles)", "High (> 10,000 titles)"],
            index=1
        )
        
        engagement_level = st.selectbox(
            "User Engagement Level",
            options=["Low","Medium","High"],
            index=1
        )
        
        st.markdown("### 🤖 AI Explanations")
        enable_gpt = st.checkbox("Enable AI-powered explanations", value=False)
        
        if enable_gpt:
            api_key = st.text_input("OpenAI API Key (optional)", type="password")
            if api_key:
                os.environ['OPENAI_API_KEY'] = api_key
    
    # Main content area
    col1, col2 = st.columns([4,1])
    
    with col1:
        st.markdown('<div class="section-header">📋 Platform Overview</div>', unsafe_allow_html=True)
        col1_1, col1_2, col1_3 = st.columns([2.5, 2.5, 3.5])
        
        with col1_1:
            st.markdown(f'<div class="metric-card"><h4>Platform</h4><h2>{platform_name}</h2></div>', unsafe_allow_html=True)
        
        with col1_2:
            st.markdown(f'<div class="metric-card"><h4>AI Level</h4><h2>{current_ai_level}</h2></div>', unsafe_allow_html=True)
        
        with col1_3:
            st.markdown(f'<div class="metric-card"><h4>Budget</h4><h2>${budget:,}</h2></div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="section-header">🎬 Content Types</div>', unsafe_allow_html=True)
        for ct in content_types:
            st.markdown(f"• {ct}")
    
    # Generate recommendations
    if st.button("🚀 Generate AI Roadmap"):
        with st.spinner("Analyzing platform and generating recommendations..."):
            platform_data = {
                'platform_name': platform_name,
                'current_ai_level': current_ai_level,
                'budget': budget,
                'content_types': [ct.lower() for ct in content_types],
                'user_base': user_base,
                'content_volume': content_volume,
                'engagement_level': engagement_level,
                'enable_gpt': enable_gpt
            }
            
            recommendations_df = generate_recommendations(platform_data, knowledge_base)
            
            if recommendations_df is None or recommendations_df.empty:
                st.warning("No AI initiatives match your criteria. Adjust budget or AI adoption level.")
                return
            
            st.markdown('<div class="section-header">🎯 AI Initiative Recommendations</div>', unsafe_allow_html=True)
            st.dataframe(recommendations_df, use_container_width=True, hide_index=True)
            
            csv = recommendations_df.to_csv(index=False)
            st.download_button(f"📥 Download Recommendations as CSV", csv, file_name=f"{platform_name}_ai_recommendations.csv", mime="text/csv")
            
            st.markdown('<div class="section-header">📊 Analysis Visualizations</div>', unsafe_allow_html=True)
            tab1, tab2, tab3 = st.tabs(["Impact vs Effort", "Timeline Roadmap", "Cost vs Impact"])
            
            with tab1:
                st.plotly_chart(create_impact_effort_chart(recommendations_df), use_container_width=True)
            with tab2:
                st.plotly_chart(create_roadmap_timeline(recommendations_df), use_container_width=True)
            with tab3:
                st.plotly_chart(create_cost_benefit_chart(recommendations_df), use_container_width=True)
            
            # Detailed recommendations
            st.markdown('<div class="section-header">📝 Detailed Recommendations</div>', unsafe_allow_html=True)
            initiatives = knowledge_base.get('ai_initiatives', [])
            
            for idx, row in recommendations_df.iterrows():
                initiative_name = row['Initiative']
                matching_initiative = next((i for i in initiatives if i.get('name')==initiative_name), None)
                
                if matching_initiative:
                    with st.expander(f"🔍 {initiative_name} - Priority Score: {row.get('Priority Score','N/A')}"):
                        col_detail1, col_detail2 = st.columns(2)
                        with col_detail1:
                            st.markdown(f"**Description:** {matching_initiative.get('description','N/A')}")
                            cost_value = row.get('Cost', f"${matching_initiative.get('cost',0):,}")
                            st.markdown(f"**Cost:** {cost_value}")
                            timeline_value = row.get('Timeline', f"{matching_initiative.get('timeline_months','N/A')} months")
                            st.markdown(f"**Timeline:** {timeline_value}")
                            ai_level = matching_initiative.get('ai_level_required','N/A').title()
                            st.markdown(f"**AI Level Required:** {ai_level}")
                        
                        with col_detail2:
                            st.markdown("**Expected Benefits:**")
                            for benefit in matching_initiative.get('benefits', []):
                                st.markdown(f"• {benefit}")
                        
                        st.markdown("**Technical Requirements:**")
                        for req in matching_initiative.get('technical_requirements', []):
                            st.markdown(f"• {req}")
                        
                        if matching_initiative.get('dependencies'):
                            st.markdown("**Dependencies:**")
                            for dep in matching_initiative['dependencies']:
                                st.markdown(f"• {dep}")
                        
                        if platform_data.get('enable_gpt', False):
                            with st.spinner("Generating AI explanation..."):
                                explanation = get_gpt_explanation(matching_initiative, platform_data)
                                st.markdown(f"**Why This Initiative:** {explanation}")
                                implementation_advice = get_implementation_advice(matching_initiative, platform_data)
                                st.markdown(f"**Implementation Advice:** {implementation_advice}")
                                roi_data = get_roi_analysis(matching_initiative, platform_data)
                                st.markdown("### 💰 ROI Analysis")
                                roi_col1, roi_col2, roi_col3 = st.columns(3)
                                roi_col1.metric("Payback Period", f"{roi_data.get('payback_period_months','N/A')} months")
                                roi_col2.metric("ROI", f"{roi_data.get('roi_percentage',0):.1f}%")
                                roi_col3.metric("Annual Benefit", f"${roi_data.get('estimated_annual_benefit',0):,.0f}")

            # Implementation Strategy: Quick Wins & Strategic Initiatives
            st.markdown('<div class="section-header">🚀 Implementation Strategy</div>', unsafe_allow_html=True)
            strategy_col1, strategy_col2 = st.columns(2)
            
            with strategy_col1:
                st.markdown("### Phase 1: Quick Wins (0-6 months)")
                quick_wins = recommendations_df[
                    (recommendations_df['Effort'] <= 5) & 
                    (recommendations_df['Impact'] >= 6)
                ]
                if not quick_wins.empty:
                    for _, row in quick_wins.head(2).iterrows():
                        st.markdown(f"• **{row['Initiative']}** - {row.get('Timeline','N/A')}")
                else:
                    st.markdown("No quick wins identified.")
            
            with strategy_col2:
                st.markdown("### Phase 2: Strategic Initiatives (6-12 months)")
                strategic = recommendations_df[
                    (recommendations_df['Effort'] > 5) & 
                    (recommendations_df['Impact'] >= 7)
                ]
                if not strategic.empty:
                    for _, row in strategic.head(2).iterrows():
                        st.markdown(f"• **{row['Initiative']}** - {row.get('Timeline','N/A')}")
                else:
                    st.markdown("Focus on Phase 1 initiatives first.")
            
            # Budget Allocation & Utilization
            st.markdown("### 💰 Budget Allocation")
            total_recommended_cost = 0
            for _, row in recommendations_df.iterrows():
                cost_str = str(row.get('Cost','0')).replace('$','').replace(',','')
                total_recommended_cost += int(float(cost_str))
            
            budget_utilization = (total_recommended_cost / budget) * 100 if budget > 0 else 0
            remaining_budget = budget - total_recommended_cost
            
            col_budget1, col_budget2, col_budget3 = st.columns(3)
            col_budget1.metric("Total Recommended Cost", f"${total_recommended_cost:,}")
            col_budget2.metric("Budget Utilization", f"{budget_utilization:.1f}%")
            col_budget3.metric("Remaining Budget", f"${remaining_budget:,}")
            st.progress(min(budget_utilization/100,1.0))
            
            if budget_utilization > 100:
                st.warning("⚠️ Recommended initiatives exceed your budget.")
            elif budget_utilization > 80:
                st.info("💡 Budget utilization is high.")
            else:
                st.success("✅ Budget allocation looks good.")

def show_about_section(knowledge_base):
    with st.sidebar:
        st.markdown("---")
        st.markdown("## ℹ️ About This Tool")
        st.markdown("""
        This tool helps streaming platforms:
        
        • **Plan** AI adoption strategies\\
        • **Prioritize** initiatives by impact/effort\\
        • **Visualize** implementation roadmaps\\
        • **Optimize** budget allocation

        Training Data:

        • Model is trained on a dataset of 50\\
        • Initiatives are recommended based on the model's predictions
        """)
        training_info = knowledge_base.get("training_stats", {})
        if training_info:
            st.markdown("---")
            st.markdown("### 🔬 Training Data Summary")
            st.markdown(f"- Rows in training CSV: {training_info.get('rows','N/A')}")
            st.markdown(f"- Initiatives observed: {training_info.get('unique_initiatives','N/A')}")
            if "cost_mean" in training_info:
                st.markdown(f"- Avg historical initiative cost: ${int(training_info['cost_mean']):,}")

if __name__ == "__main__":
    knowledge_base = load_ai_knowledge_base(training_csv_path=DEFAULT_TRAINING_CSV)
    main()
    show_about_section(knowledge_base)
