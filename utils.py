"""
Utility functions for AI Adoption Roadmap Tool
(ML-backed training + heuristic fallback)
"""

import pandas as pd
import json
from typing import List, Dict, Any
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
import os
import numpy as np

# Try to import sklearn; if unavailable, we'll gracefully fallback to heuristics.
_SKLEARN_AVAILABLE = True
try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.metrics import mean_absolute_error
except Exception:
    _SKLEARN_AVAILABLE = False

def load_ai_knowledge_base(file_path: str = "ai_use_cases.json", training_csv_path: str = None) -> Dict[str, Any]:
    """Load AI use cases from JSON and (optionally) train ML models from CSV file.
    Returns a knowledge_base dict containing ai_initiatives, content weights, ai_level_mapping,
    and training_stats (including trained models if sklearn is available)."""
    kb = {}
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            kb = json.load(f)
    except FileNotFoundError:
        st.error(f"Knowledge base file not found: {file_path}")
        return {}
    except json.JSONDecodeError as e:
        st.error(f"Error parsing JSON file: {e}")
        return {}

    # defaults if missing
    kb.setdefault('ai_initiatives', [])
    kb.setdefault('content_type_weights', {})
    kb.setdefault('ai_level_mapping', {"none":0,"basic":1,"moderate":2,"advanced":3})
    kb.setdefault('training_stats', {})

    # Attempt to load training CSV and train models
    csv_path = training_csv_path or os.environ.get("TRAINING_CSV_PATH")
    if csv_path and os.path.exists(csv_path):
        try:
            df_train = pd.read_csv(csv_path)
            # normalize columns
            df_train.columns = [c.strip().lower().replace(" ", "_") for c in df_train.columns]
            training_stats = {}
            training_stats['rows'] = len(df_train)
            training_stats['columns'] = list(df_train.columns)

            # detect relevant columns
            # costs
            cost_col = None
            if 'cost_usd' in df_train.columns:
                cost_col = 'cost_usd'
            elif 'cost' in df_train.columns:
                cost_col = 'cost'
            # timeline
            timeline_col = 'timeline_months' if 'timeline_months' in df_train.columns else None
            # initiative column
            initiative_col = 'initiative' if 'initiative' in df_train.columns else None

            # basic stats
            if cost_col:
                training_stats['cost_mean'] = float(df_train[cost_col].mean())
                training_stats['cost_median'] = float(df_train[cost_col].median())
            if timeline_col:
                training_stats['timeline_mean'] = float(df_train[timeline_col].mean())
            if initiative_col:
                training_stats['unique_initiatives'] = int(df_train[initiative_col].nunique())
                # per-initiative aggregates
                per_init = {}
                grp = df_train.groupby(initiative_col)
                for name, g in grp:
                    rec = {}
                    if cost_col and cost_col in g.columns:
                        rec['cost_mean'] = float(g[cost_col].mean())
                    if timeline_col and timeline_col in g.columns:
                        rec['timeline_mean'] = float(g[timeline_col].mean())
                    if 'impact' in g.columns:
                        rec['impact_mean'] = float(g['impact'].mean())
                    if 'effort' in g.columns:
                        rec['effort_mean'] = float(g['effort'].mean())
                    if 'content_relevance' in g.columns:
                        rec['content_relevance_mean'] = float(g['content_relevance'].mean())
                    per_init[name] = rec
                training_stats['per_initiative'] = per_init

            # Save raw df for later optional analysis
            training_stats['raw_df_head'] = df_train.head(5).to_dict(orient='records')

            # Try training models if sklearn is available and required columns exist
            models = {}
            if _SKLEARN_AVAILABLE and cost_col and timeline_col and initiative_col:
                # Build a feature engineering pipeline:
                # features: user_base, budget, content_volume (categorical),
                # engagement_level (categorical), ai_level (categorical), initiative (categorical)
                # If dataset contains these cols, use them; else try reasonable fallbacks.
                df_train_proc = df_train.copy()

                # ensure columns exist for modeling - if not present, create defaults
                df_train_proc.setdefault('user_base', df_train_proc.get('user_base', 100000))
                df_train_proc.setdefault('budget', df_train_proc.get('budget', df_train_proc[cost_col].median()))
                df_train_proc.setdefault('content_volume', df_train_proc.get('content_volume', 'medium'))
                df_train_proc.setdefault('engagement_level', df_train_proc.get('engagement_level', 'medium'))
                df_train_proc.setdefault('ai_level', df_train_proc.get('ai_level', 'basic'))
                # select model features
                feature_cols = ['user_base', 'budget', 'content_volume', 'engagement_level', 'ai_level', initiative_col]

                X = df_train_proc[feature_cols].copy()
                y_cost = df_train_proc[cost_col].copy()
                y_timeline = df_train_proc[timeline_col].copy()

                # simple preprocessing:
                # numeric: user_base, budget (fillna and clip)
                X['user_base'] = X['user_base'].fillna(0).astype(float)
                X['budget'] = X['budget'].fillna(X['budget'].median()).astype(float)
                # categorical features:
                cat_cols = ['content_volume', 'engagement_level', 'ai_level', initiative_col]

                # Column transformer + pipeline
                preprocessor = ColumnTransformer(
                    transformers=[
                        ('num', 'passthrough', ['user_base', 'budget']),
                        ('cat', OneHotEncoder(handle_unknown='ignore', sparse=False), cat_cols)
                    ], remainder='drop'
                )

                # Train/test split
                X_train, X_val, yc_train, yc_val = train_test_split(X, y_cost, test_size=0.15, random_state=42)
                _, _, yt_train, yt_val = train_test_split(X, y_timeline, test_size=0.15, random_state=42)

                # Cost model: RandomForestRegressor (robust)
                cost_pipeline = Pipeline(steps=[
                    ('pre', preprocessor),
                    ('model', RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1))
                ])
                cost_pipeline.fit(X_train, yc_train)
                yc_pred = cost_pipeline.predict(X_val)
                cost_mae = float(mean_absolute_error(yc_val, yc_pred))

                # Timeline model
                timeline_pipeline = Pipeline(steps=[
                    ('pre', preprocessor),
                    ('model', RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1))
                ])
                timeline_pipeline.fit(X_train, yt_train)
                yt_pred = timeline_pipeline.predict(X_val)
                timeline_mae = float(mean_absolute_error(yt_val, yt_pred))

                models['cost_model'] = cost_pipeline
                models['timeline_model'] = timeline_pipeline
                training_stats['models_trained'] = True
                training_stats['cost_mae'] = cost_mae
                training_stats['timeline_mae'] = timeline_mae

            else:
                training_stats['models_trained'] = False
                training_stats['note'] = "sklearn missing or required CSV columns absent; using heuristics"

            training_stats['ok'] = True
            kb['training_stats'] = training_stats
            if 'models' in locals():
                kb['models'] = models

        except Exception as e:
            st.warning(f"Failed to load/train from CSV at {csv_path}: {e}")
            kb['training_stats'] = {}
    else:
        kb['training_stats'] = {}

    return kb
    
def filter_initiatives_by_budget(initiatives: List[Dict], budget: int) -> List[Dict]:
    return [initiative for initiative in initiatives if initiative.get('cost', 0) <= budget]

def filter_initiatives_by_ai_level(initiatives: List[Dict], current_ai_level: str, ai_level_mapping: Dict) -> List[Dict]:
    current_level_value = ai_level_mapping.get(current_ai_level.lower(), 0)
    return [initiative for initiative in initiatives 
            if ai_level_mapping.get(initiative.get('ai_level_required','').lower(), 0) <= current_level_value + 1]

def calculate_content_type_score(initiative: Dict, content_types: List[str], content_weights: Dict) -> float:
    score = 1.0
    for content_type in content_types:
        if content_type.lower() in content_weights:
            initiative_id = initiative.get('id')
            if initiative_id in content_weights[content_type.lower()]:
                score *= content_weights[content_type.lower()][initiative_id]
    return score

def calculate_priority_score(initiative: Dict, content_types: List[str], content_weights: Dict) -> float:
    base_score = initiative.get('impact', 5) - initiative.get('effort', 5)
    content_bonus = calculate_content_type_score(initiative, content_types, content_weights) - 1.0
    return base_score + (content_bonus * 2)

def _safe_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default

# ---------- MAIN: generate_recommendations with ML predictions ----------
def generate_recommendations(platform_data: Dict, knowledge_base: Dict) -> pd.DataFrame:
    """Generate recommendations using trained ML models when available; fallback to heuristics otherwise."""
    initiatives = knowledge_base.get('ai_initiatives', [])
    content_weights = knowledge_base.get('content_type_weights', {})
    ai_level_mapping = knowledge_base.get('ai_level_mapping', {})

    training = knowledge_base.get('training_stats', {}) or {}
    models = knowledge_base.get('models', {})

    budget = platform_data.get('budget', 0)
    user_base = platform_data.get('user_base', 0)
    content_volume = platform_data.get('content_volume', "")
    content_types = platform_data.get('content_types', [])
    engagement = platform_data.get('engagement_level', "Medium")
    current_ai_level = platform_data.get('current_ai_level', "Basic")

    # encodings used if needed
    engagement_score = {"Low": 1, "Medium": 2, "High": 3}.get(engagement, 2)

    # Build predictions
    results = []
    rng = np.random.default_rng()

    for init in initiatives:
        name = init.get('name')
        # baseline fallback values
        base_cost = int(init.get('cost', 100000))
        base_timeline = int(init.get('timeline_months', 6))
        base_impact = int(init.get('impact', 6))
        base_effort = int(init.get('effort', 5))

        # content relevance
        content_relevance = calculate_content_type_score(init, content_types, content_weights) if content_weights else init.get('content_relevance', 1.0)

        # If we have models and sklearn available, prepare a feature row
        predicted_cost = None
        predicted_timeline = None
        if _SKLEARN_AVAILABLE and models:
            try:
                # Build a single-row DataFrame with the same feature columns used during training.
                # We use reasonable defaults for missing features.
                feat = {
                    'user_base': float(user_base or 0),
                    'budget': float(budget or 0),
                    'content_volume': content_volume or 'medium',
                    'engagement_level': engagement.lower() if isinstance(engagement, str) else 'medium',
                    'ai_level': current_ai_level.lower() if isinstance(current_ai_level, str) else 'basic',
                    'initiative': name
                }
                X_row = pd.DataFrame([feat])
                cost_model = models.get('cost_model')
                timeline_model = models.get('timeline_model')
                if cost_model:
                    c_pred = cost_model.predict(X_row)[0]
                    predicted_cost = max(1000, int(c_pred * (1 + rng.normal(0, 0.03))))
                if timeline_model:
                    t_pred = timeline_model.predict(X_row)[0]
                    predicted_timeline = max(1, int(round(t_pred * (1 + rng.normal(0, 0.05)))))
            except Exception as e:
                # If prediction fails, fallback to heuristic
                predicted_cost = None
                predicted_timeline = None

        # If no prediction available, use heuristic scaling (data-driven if training per-initiative exists)
        if predicted_cost is None:
            hist = training.get('per_initiative', {}).get(name, {})
            hist_cost = _safe_float(hist.get('cost_mean')) if hist else None
            baseline_cost = int(hist_cost) if hist_cost else base_cost

            # stronger scaling: user buckets & budget buckets
            if user_base < 100_000:
                user_scale = 0.85
            elif user_base < 1_000_000:
                user_scale = 1.2
            elif user_base < 5_000_000:
                user_scale = 1.8
            else:
                user_scale = 3.0

            if budget <= 100_000:
                budget_scale = 0.75
            elif budget <= 500_000:
                budget_scale = 0.95
            elif budget <= 2_000_000:
                budget_scale = 1.2
            else:
                budget_scale = 1.6

            vol_map = {
                "Low (< 1,000 titles)": 0.9,
                "Medium (1,000 - 10,000 titles)": 1.0,
                "High (> 10,000 titles)": 1.35
            }
            vol_scale = vol_map.get(content_volume, 1.0)

            noise = float(rng.normal(0, 0.06))
            predicted_cost = int(max(1000, baseline_cost * user_scale * budget_scale * vol_scale * max(0.6, 1 + noise)))

            # if predicted_cost is too big vs budget, create an MVP variant
            if budget > 0 and predicted_cost > 0.6 * budget:
                predicted_cost = int(max(baseline_cost * 0.35, predicted_cost * 0.6))

        if predicted_timeline is None:
            # use historical timeline or base timeline
            hist = training.get('per_initiative', {}).get(name, {})
            hist_t = _safe_float(hist.get('timeline_mean')) if hist else None
            baseline_t = int(hist_t) if hist_t else base_timeline

            # timeline increases with complexity (user scale) and effort and volume
            effort_mult = 1 + (base_effort - 3) * 0.08
            if user_base < 100_000:
                user_scale = 0.85
            elif user_base < 1_000_000:
                user_scale = 1.15
            elif user_base < 5_000_000:
                user_scale = 1.6
            else:
                user_scale = 2.2

            vol_map = {
                "Low (< 1,000 titles)": 0.95,
                "Medium (1,000 - 10,000 titles)": 1.0,
                "High (> 10,000 titles)": 1.25
            }
            vol_scale = vol_map.get(content_volume, 1.0)

            t_noise = float(rng.normal(0, 0.08))
            predicted_timeline = int(max(1, round(baseline_t * (0.9 + (user_scale - 1) * 0.33) * effort_mult * (1 + t_noise) * vol_scale)))

        # Impact & effort dynamic adjustment
        impact = min(10, max(1, int(round(base_impact + (engagement_score - 2) * 0.9))))
        effort = min(10, max(1, int(round(base_effort - ( ( {'none':0,'basic':1,'moderate':2,'advanced':3}.get(current_ai_level.lower(),1) - 1) * 0.9 )))))

        # boost for UGC moderation
        if "moderation" in (name or "").lower() and any(ct.lower() == "ugc" for ct in content_types):
            impact = min(10, impact + 2)
        if "recommend" in (name or "").lower() and engagement_score >= 3:
            impact = min(10, impact + 1)

        # priority scoring (lower cost & higher impact preferred)
        global_cost_mean = training.get('cost_mean') or predicted_cost
        cost_penalty = (predicted_cost / max(1.0, global_cost_mean))
        priority = (impact * 2.0) - effort - (cost_penalty * 0.55) + (content_relevance - 1.0) * 1.2
        priority += float(rng.uniform(-0.4, 0.4))

        results.append({
            "Initiative": name,
            "Impact": int(impact),
            "Effort": int(effort),
            "Cost": f"${int(predicted_cost):,}",
            "Timeline": f"{int(predicted_timeline)} months",
            "Priority Score": round(priority, 2),
            "Content Relevance": round(float(content_relevance), 2)
        })

    df = pd.DataFrame(results)
    if df.empty:
        return df

    df = df.sort_values(by="Priority Score", ascending=False).reset_index(drop=True)

    # Budget-aware selection: pick top until budget expires (if budget specified)
    if budget and budget > 0:
        chosen = []
        running = 0
        for _, r in df.iterrows():
            c = int(str(r['Cost']).replace("$", "").replace(",", ""))
            if running + c <= budget:
                chosen.append(r)
                running += c
        if chosen:
            df = pd.DataFrame(chosen).reset_index(drop=True)
        else:
            # fallback: return the cheapest initiative
            df['cost_int'] = df['Cost'].str.replace("$", "").str.replace(",", "").astype(int)
            df = df.sort_values('cost_int').drop(columns=['cost_int']).head(1).reset_index(drop=True)

    return df

def create_impact_effort_chart(recommendations_df: pd.DataFrame) -> go.Figure:
    if recommendations_df is None or recommendations_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No recommendations available", xref="paper", yref="paper",
                           x=0.5, y=0.5, showarrow=False, font=dict(size=16))
        return fig

    impact = recommendations_df['Impact']
    effort = recommendations_df['Effort']
    initiatives = recommendations_df['Initiative']
    priority_scores = recommendations_df['Priority Score']

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=effort, y=impact, mode='markers+text', text=initiatives, textposition="top center",
        marker=dict(size=20, color=priority_scores, colorscale='RdYlGn', showscale=True,
                    colorbar=dict(title="Priority Score")),
        hovertemplate='<b>%{text}</b><br>Impact: %{y}<br>Effort: %{x}<br>Priority Score: %{marker.color}<extra></extra>'
    ))
    fig.update_layout(title="AI Initiatives: Impact vs Effort Analysis",
                      xaxis_title="Effort Level (1-10)", yaxis_title="Impact Level (1-10)",
                      hovermode='closest', width=800, height=600)
    return fig

def create_roadmap_timeline(recommendations_df: pd.DataFrame) -> go.Figure:
    if recommendations_df is None or recommendations_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No roadmap available", xref="paper", yref="paper",
                           x=0.5, y=0.5, showarrow=False, font=dict(size=16))
        return fig

    timeline_data = []
    current_month = 0
    for idx, row in recommendations_df.iterrows():
        initiative = row['Initiative']
        try:
            timeline_months = int(str(row['Timeline']).split()[0])
        except Exception:
            timeline_months = 1
        timeline_data.append({'Task': initiative, 'Start': f"Month {current_month + 1}",
                              'Finish': f"Month {current_month + timeline_months}",
                              'Duration': timeline_months, 'Priority': row['Priority Score']})
        current_month += timeline_months

    fig = go.Figure()
    colors = px.colors.qualitative.Set3
    for i, task in enumerate(timeline_data):
        fig.add_trace(go.Scatter(x=[task['Duration']], y=[task['Task']], mode='markers',
                                 marker=dict(size=15, color=colors[i % len(colors)], opacity=0.7),
                                 name=task['Task'],
                                 hovertemplate=f'<b>{task["Task"]}</b><br>Duration: {task["Duration"]} months<br>Priority Score: {task["Priority"]}<extra></extra>'))
    fig.update_layout(title="AI Adoption Roadmap Timeline", xaxis_title="Timeline (Months)",
                      yaxis_title="AI Initiatives", showlegend=False, width=800,
                      height=max(400, len(timeline_data) * 40))
    return fig

def create_cost_benefit_chart(recommendations_df: pd.DataFrame) -> go.Figure:
    if recommendations_df is None or recommendations_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available", xref="paper", yref="paper",
                           x=0.5, y=0.5, showarrow=False, font=dict(size=16))
        return fig
    costs = recommendations_df['Cost'].str.replace('$', '').str.replace(',', '').astype(int)
    impacts = recommendations_df['Impact']
    initiatives = recommendations_df['Initiative']

    fig = go.Figure()
    fig.add_trace(go.Bar(x=initiatives, y=impacts, marker_color=costs, marker_colorscale='Viridis',
                         text=costs, texttemplate='$%{text:,}', textposition='outside',
                         hovertemplate='<b>%{x}</b><br>Impact: %{y}<br>Cost: $%{marker.color:,}<extra></extra>'))
    fig.update_layout(title="AI Initiatives: Cost vs Impact Analysis", xaxis_title="AI Initiatives",
                      yaxis_title="Impact Level (1-10)", xaxis_tickangle=-45, width=800, height=500)
    return fig
