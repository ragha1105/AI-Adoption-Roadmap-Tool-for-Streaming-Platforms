"""
GPT Integration for AI Adoption Roadmap Tool
Provides human-readable explanations for recommendations
"""

import os
import streamlit as st
from typing import Dict, List, Any
import json

def get_gpt_explanation(initiative: Dict, platform_data: Dict) -> str:
    """
    Generate GPT explanation for why an AI initiative is recommended
    """
    try:
        import openai
        
        # Check if OpenAI API key is available
        api_key = os.getenv('OPENAI_API_KEY') or st.secrets.get('OPENAI_API_KEY')
        
        if not api_key:
            return _get_fallback_explanation(initiative, platform_data)
        
        # Set up OpenAI client
        client = openai.OpenAI(api_key=api_key)
        
        # Create prompt for explanation
        prompt = f"""
        You are an AI consultant helping streaming platforms adopt AI technologies.
        
        Platform Context:
        - Platform: {platform_data.get('platform_name', 'Unknown')}
        - Current AI Level: {platform_data.get('current_ai_level', 'None')}
        - Budget: ${platform_data.get('budget', 0):,}
        - Content Types: {', '.join(platform_data.get('content_types', []))}
        - User Base: {platform_data.get('user_base', 0):,} users
        
        Recommended AI Initiative:
        - Name: {initiative['name']}
        - Description: {initiative['description']}
        - Impact Score: {initiative['impact']}/10
        - Effort Score: {initiative['effort']}/10
        - Cost: ${initiative['cost']:,}
        - Timeline: {initiative['timeline_months']} months
        
        Please provide a concise, business-focused explanation (2-3 sentences) of why this AI initiative is recommended for this platform. Focus on:
        1. The specific business value
        2. Why it's a good fit for their content types
        3. How it aligns with their current AI level and budget
        
        Be specific and actionable.
        """
        
        # Make API call
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an expert AI consultant specializing in streaming platform technology adoption."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=200,
            temperature=0.7
        )
        
        return response.choices[0].message.content.strip()
        
    except Exception as e:
        st.warning(f"Could not generate GPT explanation: {str(e)}")
        return _get_fallback_explanation(initiative, platform_data)

def _get_fallback_explanation(initiative: Dict, platform_data: Dict) -> str:
    """
    Generate fallback explanation when GPT is not available
    """
    initiative_name = initiative['name']
    content_types = platform_data.get('content_types', [])
    budget = platform_data.get('budget', 0)
    current_ai_level = platform_data.get('current_ai_level', 'None')
    
    explanations = {
        "Recommendation System": f"This initiative is ideal for your platform because recommendation systems significantly improve user engagement for {', '.join(content_types)} content. With a ${budget:,} budget, you can implement a robust system that will increase content consumption and user retention.",
        
        "Automated Content Moderation": f"Given your {', '.join(content_types)} content, automated moderation is crucial for maintaining platform quality and compliance. This AI solution will reduce manual moderation costs while ensuring consistent content standards.",
        
        "Automated Subtitles & Translation": f"For {', '.join(content_types)} content, automated subtitles will expand your global audience reach and improve accessibility. This is especially valuable for content that needs to be localized for international markets.",
        
        "Predictive Analytics": f"With your current AI level of {current_ai_level}, predictive analytics will provide valuable insights into user behavior and content performance. This will help optimize your content strategy and reduce churn.",
        
        "Ad Targeting & Dynamic Pricing": f"Given your budget of ${budget:,}, this advanced AI initiative can significantly increase revenue through optimized ad placement and dynamic pricing strategies. This is particularly effective for platforms with diverse content types.",
        
        "Video Indexing & Metadata Generation": f"Automated video indexing will improve content discoverability across your {', '.join(content_types)} library. This foundational AI capability will enhance search functionality and content organization."
    }
    
    return explanations.get(initiative_name, 
        f"This AI initiative aligns well with your platform's content types and budget. It offers strong ROI potential for {current_ai_level} AI adoption level.")

def get_implementation_advice(initiative: Dict, platform_data: Dict) -> str:
    """
    Generate implementation advice for an AI initiative
    """
    initiative_name = initiative['name']
    current_ai_level = platform_data.get('current_ai_level', 'None')
    budget = platform_data.get('budget', 0)
    
    advice_templates = {
        "Recommendation System": {
            "None": "Start with collaborative filtering algorithms. Focus on collecting user interaction data first.",
            "Basic": "Enhance existing systems with content-based filtering. Consider implementing deep learning models.",
            "Moderate": "Implement hybrid recommendation systems with real-time personalization capabilities.",
            "Advanced": "Deploy state-of-the-art transformer-based models with multi-modal content understanding."
        },
        "Automated Content Moderation": {
            "None": "Begin with rule-based systems and gradually introduce ML models. Start with text moderation.",
            "Basic": "Implement computer vision models for image/video moderation. Use pre-trained models initially.",
            "Moderate": "Deploy custom models trained on your platform's content. Implement real-time moderation.",
            "Advanced": "Use ensemble models with human-in-the-loop validation. Implement adaptive learning systems."
        },
        "Automated Subtitles & Translation": {
            "None": "Start with cloud-based transcription services. Focus on major languages first.",
            "Basic": "Implement custom ASR models. Add automatic translation for key markets.",
            "Moderate": "Deploy real-time subtitle generation. Integrate with content delivery networks.",
            "Advanced": "Use advanced neural translation models. Implement context-aware subtitle generation."
        },
        "Predictive Analytics": {
            "None": "Begin with basic statistical analysis. Focus on user engagement metrics.",
            "Basic": "Implement machine learning models for churn prediction. Use existing analytics tools.",
            "Moderate": "Deploy advanced ML pipelines with real-time predictions. Implement A/B testing frameworks.",
            "Advanced": "Use deep learning models with multi-modal data. Implement automated model retraining."
        },
        "Ad Targeting & Dynamic Pricing": {
            "None": "Start with basic demographic targeting. Implement simple pricing rules.",
            "Basic": "Use machine learning for ad optimization. Implement dynamic pricing algorithms.",
            "Moderate": "Deploy real-time bidding systems. Use advanced targeting models.",
            "Advanced": "Implement reinforcement learning for pricing. Use multi-objective optimization."
        },
        "Video Indexing & Metadata Generation": {
            "None": "Start with basic metadata extraction. Use existing video analysis APIs.",
            "Basic": "Implement custom computer vision models. Focus on scene detection and tagging.",
            "Moderate": "Deploy advanced content understanding models. Implement automated tagging systems.",
            "Advanced": "Use state-of-the-art video understanding models. Implement real-time indexing."
        }
    }
    
    initiative_advice = advice_templates.get(initiative_name, {})
    return initiative_advice.get(current_ai_level, 
        f"Start with basic implementation and gradually scale up based on your platform's growth and AI maturity.")

def get_roi_analysis(initiative: Dict, platform_data: Dict) -> Dict[str, Any]:
    """
    Generate ROI analysis for an AI initiative
    """
    initiative_name = initiative['name']
    cost = initiative['cost']
    timeline = initiative['timeline_months']
    user_base = platform_data.get('user_base', 0)
    content_volume = platform_data.get('content_volume', 'Medium')
    
    # ROI calculations based on initiative type
    roi_data = {
        "Recommendation System": {
            "revenue_increase": 0.25,  # 25% increase in engagement
            "cost_reduction": 0.15,    # 15% reduction in content discovery costs
            "payback_period": 8        # months
        },
        "Automated Content Moderation": {
            "revenue_increase": 0.05,  # 5% increase due to better content quality
            "cost_reduction": 0.70,    # 70% reduction in manual moderation
            "payback_period": 6        # months
        },
        "Automated Subtitles & Translation": {
            "revenue_increase": 0.20,  # 20% increase from global reach
            "cost_reduction": 0.60,    # 60% reduction in subtitle costs
            "payback_period": 10       # months
        },
        "Predictive Analytics": {
            "revenue_increase": 0.15,  # 15% increase from better decisions
            "cost_reduction": 0.30,    # 30% reduction in churn
            "payback_period": 12       # months
        },
        "Ad Targeting & Dynamic Pricing": {
            "revenue_increase": 0.30,  # 30% increase in ad revenue
            "cost_reduction": 0.20,    # 20% reduction in ad waste
            "payback_period": 14       # months
        },
        "Video Indexing & Metadata Generation": {
            "revenue_increase": 0.10,  # 10% increase from better search
            "cost_reduction": 0.40,    # 40% reduction in manual tagging
            "payback_period": 8        # months
        }
    }
    
    initiative_roi = roi_data.get(initiative_name, {
        "revenue_increase": 0.15,
        "cost_reduction": 0.25,
        "payback_period": 10
    })
    
    # Calculate estimated benefits (simplified)
    monthly_revenue_estimate = user_base * 10  # Assume $10 ARPU
    annual_revenue_increase = monthly_revenue_estimate * 12 * initiative_roi["revenue_increase"]
    annual_cost_savings = cost * initiative_roi["cost_reduction"]
    total_annual_benefit = annual_revenue_increase + annual_cost_savings
    
    return {
        "estimated_annual_benefit": total_annual_benefit,
        "payback_period_months": initiative_roi["payback_period"],
        "roi_percentage": ((total_annual_benefit - cost) / cost) * 100,
        "revenue_increase_percentage": initiative_roi["revenue_increase"] * 100,
        "cost_reduction_percentage": initiative_roi["cost_reduction"] * 100
    }


