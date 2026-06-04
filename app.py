import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from scipy.stats import poisson
from itertools import product

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Football Predictor Pro",
    page_icon="⚽",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ============================================================
# CUSTOM CSS - DARK MODE + MOBILE FRIENDLY
# ============================================================
st.markdown("""
<style>
    /* Root dark theme */
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
        color: #e0e0e0;
    }

    /* Main container */
    .main .block-container {
        max-width: 480px;
        padding: 1rem 1.5rem;
    }

    /* Headers */
    h1 {
        color: #00d4ff !important;
        text-align: center;
        font-size: 1.8rem !important;
        font-weight: 800 !important;
        margin-bottom: 0.3rem !important;
        text-shadow: 0 0 20px rgba(0, 212, 255, 0.3);
    }

    h2, h3 {
        color: #ffffff !important;
        font-size: 1.1rem !important;
        font-weight: 600 !important;
        margin-top: 1.2rem !important;
        margin-bottom: 0.6rem !important;
    }

    /* Subtitle */
    .subtitle {
        text-align: center;
        color: #8892b0;
        font-size: 0.85rem;
        margin-bottom: 1.5rem;
    }

    /* Metric cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1rem;
        text-align: center;
        backdrop-filter: blur(10px);
        transition: transform 0.2s, box-shadow 0.2s;
    }

    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 32px rgba(0, 212, 255, 0.1);
    }

    .metric-value {
        font-size: 1.6rem;
        font-weight: 800;
        color: #00d4ff;
    }

    .metric-label {
        font-size: 0.75rem;
        color: #8892b0;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.3rem;
    }

    /* Probability bars */
    .prob-bar-container {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.5rem;
    }

    .prob-bar {
        height: 8px;
        border-radius: 4px;
        background: rgba(255, 255, 255, 0.1);
        overflow: hidden;
        margin-top: 0.4rem;
    }

    .prob-bar-fill {
        height: 100%;
        border-radius: 4px;
        transition: width 0.8s ease-out;
    }

    .prob-text {
        display: flex;
        justify-content: space-between;
        font-size: 0.85rem;
    }

    .prob-label {
        color: #ccd6f6;
        font-weight: 500;
    }

    .prob-value {
        color: #00d4ff;
        font-weight: 700;
    }

    /* Score prediction card */
    .score-card {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.1) 0%, rgba(138, 43, 226, 0.1) 100%);
        border: 1px solid rgba(0, 212, 255, 0.2);
        border-radius: 20px;
        padding: 1.5rem;
        text-align: center;
        margin: 1rem 0;
    }

    .score-display {
        font-size: 3rem;
        font-weight: 900;
        color: #ffffff;
        text-shadow: 0 0 30px rgba(0, 212, 255, 0.5);
        letter-spacing: 0.5rem;
    }

    .score-teams {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.5rem;
    }

    .team-name-pred {
        font-size: 0.9rem;
        font-weight: 600;
        color: #ccd6f6;
        max-width: 40%;
        text-align: center;
    }

    .vs-text {
        color: #00d4ff;
        font-size: 0.8rem;
        font-weight: 700;
    }

    /* Select boxes */
    div[data-testid="stSelectbox"] > div > div {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 12px !important;
    }

    div[data-testid="stSelectbox"] label {
        color: #8892b0 !important;
        font-size: 0.8rem !important;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Button */
    .stButton > button {
        background: linear-gradient(135deg, #00d4ff 0%, #8a2be2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.8rem 2rem !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        width: 100% !important;
        transition: all 0.3s !important;
        box-shadow: 0 4px 15px rgba(0, 212, 255, 0.3) !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(0, 212, 255, 0.5) !important;
    }

    /* Divider */
    .custom-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(0, 212, 255, 0.3), transparent);
        margin: 1.5rem 0;
    }

    /* Heatmap cell styling */
    .heatmap-legend {
        text-align: center;
        font-size: 0.75rem;
        color: #8892b0;
        margin-top: 0.5rem;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #555;
        font-size: 0.7rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid rgba(255, 255, 255, 0.05);
    }

    /* Hide default streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Mobile optimizations */
    @media (max-width: 480px) {
        .main .block-container {
            padding: 0.5rem 1rem;
        }
        h1 {
            font-size: 1.5rem !important;
        }
        .score-display {
            font-size: 2.5rem;
        }
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# TEAM DATA - SIMULATED HISTORICAL STRENGTHS
# ============================================================
TEAMS = {
    "Manchester City": {"attack": 2.4, "defense": 0.7, "home_adv": 0.3, "color": "#6CABDD"},
    "Arsenal": {"attack": 2.1, "defense": 0.8, "home_adv": 0.25, "color": "#EF0107"},
    "Liverpool": {"attack": 2.3, "defense": 0.75, "home_adv": 0.35, "color": "#C8102E"},
    "Manchester United": {"attack": 1.7, "defense": 1.1, "home_adv": 0.3, "color": "#DA291C"},
    "Chelsea": {"attack": 1.8, "defense": 1.0, "home_adv": 0.25, "color": "#034694"},
    "Tottenham": {"attack": 1.9, "defense": 1.2, "home_adv": 0.2, "color": "#132257"},
    "Newcastle": {"attack": 1.8, "defense": 0.9, "home_adv": 0.3, "color": "#241F20"},
    "Aston Villa": {"attack": 1.7, "defense": 1.0, "home_adv": 0.25, "color": "#95BFE5"},
    "Brighton": {"attack": 1.6, "defense": 1.1, "home_adv": 0.15, "color": "#0057B8"},
    "West Ham": {"attack": 1.5, "defense": 1.3, "home_adv": 0.2, "color": "#7A263A"},
    "Brentford": {"attack": 1.5, "defense": 1.2, "home_adv": 0.15, "color": "#E30613"},
    "Crystal Palace": {"attack": 1.3, "defense": 1.3, "home_adv": 0.15, "color": "#1B458F"},
    "Fulham": {"attack": 1.4, "defense": 1.3, "home_adv": 0.1, "color": "#FFFFFF"},
    "Everton": {"attack": 1.2, "defense": 1.2, "home_adv": 0.15, "color": "#003399"},
    "Wolves": {"attack": 1.3, "defense": 1.3, "home_adv": 0.1, "color": "#FDB913"},
    "Bournemouth": {"attack": 1.4, "defense": 1.4, "home_adv": 0.1, "color": "#DA291C"},
    "Nott'm Forest": {"attack": 1.3, "defense": 1.3, "home_adv": 0.15, "color": "#DD0000"},
    "Burnley": {"attack": 1.1, "defense": 1.5, "home_adv": 0.1, "color": "#6C1D45"},
    "Luton Town": {"attack": 1.2, "defense": 1.6, "home_adv": 0.1, "color": "#F78F1E"},
    "Sheffield Utd": {"attack": 1.0, "defense": 1.6, "home_adv": 0.1, "color": "#EE2737"},
}

# ============================================================
# POISSON MODEL FUNCTIONS
# ============================================================
def calculate_expected_goals(home_team, away_team):
    """Calculate expected goals using Poisson model with team strengths."""
    home = TEAMS[home_team]
    away = TEAMS[away_team]

    # Base expected goals
    home_xg = home["attack"] * away["defense"] * (1 + home["home_adv"])
    away_xg = away["attack"] * home["defense"] * (1 - home["home_adv"] * 0.3)

    # Add some randomness for realism
    np.random.seed(hash(home_team + away_team) % 2**32)
    home_xg += np.random.normal(0, 0.1)
    away_xg += np.random.normal(0, 0.1)

    return max(home_xg, 0.1), max(away_xg, 0.1)

def poisson_predict(home_xg, away_xg, max_goals=6):
    """Generate score probability matrix using Poisson distribution."""
    probs = np.zeros((max_goals + 1, max_goals + 1))

    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            probs[i, j] = poisson.pmf(i, home_xg) * poisson.pmf(j, away_xg)

    return probs

def get_match_probabilities(probs):
    """Calculate win/draw/loss probabilities from score matrix."""
    home_win = np.sum(np.tril(probs, -1))
    draw = np.sum(np.diag(probs))
    away_win = np.sum(np.triu(probs, 1))

    return home_win, draw, away_win

def get_most_likely_score(probs):
    """Find the most probable scoreline."""
    max_idx = np.unravel_index(np.argmax(probs), probs.shape)
    return max_idx[0], max_idx[1], probs[max_idx]

def get_over_under_probs(probs):
    """Calculate over/under 2.5 goals probabilities."""
    total_goals = 0
    over_prob = 0

    for i in range(probs.shape[0]):
        for j in range(probs.shape[1]):
            if i + j > 2.5:
                over_prob += probs[i, j]

    under_prob = 1 - over_prob
    return over_prob, under_prob

def get_top_scorelines(probs, n=5):
    """Get top N most likely scorelines."""
    flat_probs = probs.flatten()
    top_indices = np.argsort(flat_probs)[::-1][:n]

    scorelines = []
    for idx in top_indices:
        i, j = np.unravel_index(idx, probs.shape)
        scorelines.append((i, j, flat_probs[idx]))

    return scorelines

# ============================================================
# UI COMPONENTS
# ============================================================
def render_header():
    st.markdown("""
        <h1>⚽ Football Predictor Pro</h1>
        <div class="subtitle">Poisson Distribution Model • Match Analysis</div>
    """, unsafe_allow_html=True)

def render_team_selectors():
    col1, col2 = st.columns(2)

    with col1:
        home_team = st.selectbox(
            "🏠 HOME TEAM",
            options=list(TEAMS.keys()),
            index=0,
            key="home_select"
        )

    with col2:
        away_team = st.selectbox(
            "✈️ AWAY TEAM",
            options=[t for t in TEAMS.keys() if t != home_team],
            index=1,
            key="away_select"
        )

    return home_team, away_team

def render_score_prediction(home_team, away_team, home_goals, away_goals, prob):
    st.markdown(f"""
        <div class="score-card">
            <div class="score-teams">
                <span class="team-name-pred">{home_team}</span>
                <span class="vs-text">VS</span>
                <span class="team-name-pred">{away_team}</span>
            </div>
            <div class="score-display">{home_goals} — {away_goals}</div>
            <div style="color: #00d4ff; font-size: 0.85rem; margin-top: 0.5rem;">
                Most Likely Scoreline • {prob*100:.1f}%
            </div>
        </div>
    """, unsafe_allow_html=True)

def render_probabilities(home_win, draw, away_win, home_team, away_team):
    st.markdown("<h3>📊 Match Outcome Probabilities</h3>", unsafe_allow_html=True)

    probs = [
        (f"{home_team} Win", home_win, "#00d4ff"),
        ("Draw", draw, "#ffd700"),
        (f"{away_team} Win", away_win, "#ff6b6b")
    ]

    for label, prob, color in probs:
        st.markdown(f"""
            <div class="prob-bar-container">
                <div class="prob-text">
                    <span class="prob-label">{label}</span>
                    <span class="prob-value">{prob*100:.1f}%</span>
                </div>
                <div class="prob-bar">
                    <div class="prob-bar-fill" style="width: {prob*100}%; background: linear-gradient(90deg, {color}, {color}88);"></div>
                </div>
            </div>
        """, unsafe_allow_html=True)

def render_over_under(over_prob, under_prob):
    st.markdown("<h3>🎯 Over / Under 2.5 Goals</h3>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color: #00ff88;">Over 2.5</div>
                <div class="metric-label">{over_prob*100:.1f}% Probability</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color: #ff6b6b;">Under 2.5</div>
                <div class="metric-label">{under_prob*100:.1f}% Probability</div>
            </div>
        """, unsafe_allow_html=True)

def render_expected_goals(home_xg, away_xg, home_team, away_team):
    st.markdown("<h3>📈 Expected Goals (xG)</h3>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{home_xg:.2f}</div>
                <div class="metric-label">{home_team} xG</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{away_xg:.2f}</div>
                <div class="metric-label">{away_team} xG</div>
            </div>
        """, unsafe_allow_html=True)

def render_score_heatmap(probs, home_team, away_team):
    st.markdown("<h3>🔥 Scoreline Probability Heatmap</h3>", unsafe_allow_html=True)

    # Create probability DataFrame
    df = pd.DataFrame(
        probs,
        index=[f"{i}" for i in range(probs.shape[0])],
        columns=[f"{j}" for j in range(probs.shape[1])]
    )

    fig = go.Figure(data=go.Heatmap(
        z=probs,
        x=[f"{j}" for j in range(probs.shape[1])],
        y=[f"{i}" for i in range(probs.shape[0])],
        colorscale=[
            [0, "#0f0f1a"],
            [0.1, "#1a1a3e"],
            [0.3, "#16213e"],
            [0.5, "#0f3460"],
            [0.7, "#00d4ff"],
            [1, "#ffffff"]
        ],
        text=[[f"{probs[i,j]*100:.1f}%" for j in range(probs.shape[1])] for i in range(probs.shape[0])],
        texttemplate="%{text}",
        textfont={"size": 10, "color": "white"},
        hovertemplate=f"{home_team}: %{{y}} goals<br>{away_team}: %{{x}} goals<br>Probability: %{{z:.2%}}<extra></extra>"
    ))

    fig.update_layout(
        xaxis_title=f"{away_team} Goals",
        yaxis_title=f"{home_team} Goals",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0", size=12),
        height=400,
        margin=dict(l=50, r=50, t=30, b=50)
    )

    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

def render_top_scorelines(scorelines, home_team, away_team):
    st.markdown("<h3>🏆 Top 5 Most Likely Scorelines</h3>", unsafe_allow_html=True)

    for i, (hg, ag, prob) in enumerate(scorelines, 1):
        st.markdown(f"""
            <div class="prob-bar-container">
                <div class="prob-text">
                    <span class="prob-label">#{i} {home_team} {hg} — {ag} {away_team}</span>
                    <span class="prob-value">{prob*100:.1f}%</span>
                </div>
                <div class="prob-bar">
                    <div class="prob-bar-fill" style="width: {prob*100}%; background: linear-gradient(90deg, #8a2be2, #00d4ff);"></div>
                </div>
            </div>
        """, unsafe_allow_html=True)

def render_team_stats(home_team, away_team):
    st.markdown("<h3>📋 Team Statistics</h3>", unsafe_allow_html=True)

    home = TEAMS[home_team]
    away = TEAMS[away_team]

    stats_data = {
        "Metric": ["Attack Strength", "Defense Strength", "Home Advantage"],
        home_team: [f"{home['attack']:.1f}", f"{home['defense']:.1f}", f"{home['home_adv']:.2f}"],
        away_team: [f"{away['attack']:.1f}", f"{away['defense']:.1f}", "N/A (Away)"]
    }

    df_stats = pd.DataFrame(stats_data)

    fig = go.Figure(data=[go.Table(
        header=dict(
            values=list(df_stats.columns),
            fill_color="rgba(0, 212, 255, 0.2)",
            align="center",
            font=dict(color="white", size=13),
            line_color="rgba(255,255,255,0.1)",
            height=40
        ),
        cells=dict(
            values=[df_stats[col] for col in df_stats.columns],
            fill_color="rgba(255, 255, 255, 0.03)",
            align="center",
            font=dict(color="#ccd6f6", size=12),
            line_color="rgba(255,255,255,0.05)",
            height=35
        )
    )])

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=0, b=0),
        height=160
    )

    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

def render_footer():
    st.markdown("""
        <div class="footer">
            Football Predictor Pro • Poisson Distribution Model<br>
            Predictions are simulated based on historical team strengths
        </div>
    """, unsafe_allow_html=True)

# ============================================================
# MAIN APP
# ============================================================
def main():
    render_header()

    # Team selection
    home_team, away_team = render_team_selectors()

    # Predict button
    st.markdown("<div style='margin: 1rem 0;'></div>", unsafe_allow_html=True)
    predict_clicked = st.button("🔮 GENERATE PREDICTION", use_container_width=True)

    if predict_clicked:
        with st.spinner("Calculating probabilities..."):
            # Calculate predictions
            home_xg, away_xg = calculate_expected_goals(home_team, away_team)
            probs = poisson_predict(home_xg, away_xg)
            home_win, draw, away_win = get_match_probabilities(probs)
            most_likely_hg, most_likely_ag, most_likely_prob = get_most_likely_score(probs)
            over_prob, under_prob = get_over_under_probs(probs)
            top_scores = get_top_scorelines(probs)

            # Divider
            st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)

            # Main score prediction
            render_score_prediction(home_team, away_team, most_likely_hg, most_likely_ag, most_likely_prob)

            # Expected goals
            render_expected_goals(home_xg, away_xg, home_team, away_team)

            # Divider
            st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)

            # Match outcome probabilities
            render_probabilities(home_win, draw, away_win, home_team, away_team)

            # Divider
            st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)

            # Over/Under
            render_over_under(over_prob, under_prob)

            # Divider
            st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)

            # Top scorelines
            render_top_scorelines(top_scores, home_team, away_team)

            # Divider
            st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)

            # Heatmap
            render_score_heatmap(probs, home_team, away_team)

            # Divider
            st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)

            # Team stats
            render_team_stats(home_team, away_team)
    else:
        # Show placeholder when no prediction yet
        st.markdown("""
            <div style="text-align: center; padding: 3rem 1rem; color: #555;">
                <div style="font-size: 3rem; margin-bottom: 1rem;">⚽</div>
                <div style="font-size: 1rem; color: #8892b0;">
                    Select two teams and click<br>
                    <b style="color: #00d4ff;">Generate Prediction</b> to begin
                </div>
            </div>
        """, unsafe_allow_html=True)

    render_footer()

if __name__ == "__main__":
    main()
