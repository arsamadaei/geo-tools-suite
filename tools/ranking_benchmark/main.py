#installing dependencies 
import sys
import os
# Add the project root to sys.path to allow importing from core
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from matplotlib import lines
import pandas as pd

from core.session import Prompt_session
from core import locations as Locations
from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed

import re
from rapidfuzz import fuzz
import plotly.graph_objects as go

# import whats imported in prompt.py to avoid circular imports
try:
    from openai import OpenAI
    from anthropic import Anthropic
    from google import genai
    from dotenv import load_dotenv
    import os
    import csv
    from datetime import datetime
    from tqdm.auto import tqdm
    import sys

    import tomllib
    import matplotlib.pyplot as plt
    import numpy as np
    import random

except:
    import subprocess
    import sys

    subprocess.check_call([sys.executable, "-m", "pip", "install", "openai", "python-dotenv", "tomli", "matplotlib", "numpy", "anthropic", "google-generativeai", "tqdm", "rapidfuzz", "plotly"])
    from openai import OpenAI
    from anthropic import Anthropic
    from google import genai

    from dotenv import load_dotenv
    import os
    import csv
    from datetime import datetime
    from tqdm.auto import tqdm
    import sys
    import tomllib
    import matplotlib.pyplot as plt
    import numpy as np
    import random
    from rapidfuzz import fuzz
    import plotly.graph_objects as go

load_dotenv()

def validate_csv_format(csv_string):
    if not csv_string or not csv_string.strip():
        return False
    
    reader = csv.reader(StringIO(csv_string))
    for line in reader:        
        if len(line) != 3:
            return False
        rank, name, reason = line
        if not rank.isdigit():
            return False
        if not name:
            return False
        if not reason:
            return False
    return True


def get_next_session_number(filename):
    if not os.path.exists(filename):
        return 1

    max_session = 0
    with open(filename, "r", newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        for row in reader:
            if not row:
                continue
            try:
                session = int(row[0].strip())
            except (ValueError, IndexError):
                continue
            max_session = max(max_session, session)

    return max_session + 1


def save_session_data_to_csv(prompt, trial_number, response, location, failure_rate, provider, session_id=None, filename="ranking_test_data.csv"):
    if not response and not validate_csv_format(response):
        return
    
    csv_data = csv.reader(StringIO(response))

    if session_id is None:
        session_id = get_next_session_number(filename)

    header = [
        "session",
        "trial",
        "failure_rate",
        "provider",
        "prompt",
        "location",
        "rank",
        "name",
        "reason"
    ]
    
    rows = []
    for line in csv_data:
        normalized_line = [item.strip().lower() for item in line]
        rows.append([session_id, trial_number, failure_rate, provider, prompt, location, *normalized_line])

    write_header = not os.path.exists(filename)
    with open(filename, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        if write_header:
            writer.writerow(header)
        writer.writerows(rows)


class openai_prompt_session(Prompt_session):
    def __init__(self, prompts, failure_rate, prescript, postscript, locations):
        super().__init__(
            prompts,
            failure_rate,
            prescript,
            postscript,
            locations,
            prompt_template=(
                "{prescript} {prompt} {postscript} {location}. format the response as a csv with the following columns: "
                "Rank, Name, reason for ranking. Do not include any text other than the csv data. "
                "Do not include any headers in the csv data."
            ),
            validate_fn=validate_csv_format,
            save_fn=save_session_data_to_csv,
            session_id_fn=lambda: get_next_session_number("ranking_test_data.csv"),
            progress_wrapper=lambda iterable, **kwargs: tqdm(
                iterable,
                file=sys.stderr,
                dynamic_ncols=True,
                disable=False,
                **kwargs,
            ),
        )
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.client = OpenAI(api_key=self.api_key)
        self.model = "gpt-5.5"

    def get_response(self, _prompt="", _preprompt="", _postprompt=""):
        if _prompt:
            prompt = _preprompt + _prompt + _postprompt
        else:
            prompt, _ = self.generate_prompt(random.choice(self.prompts))

        tqdm.write(f"\n--- Prompt ---")
        tqdm.write("Input >>> %s" % prompt)
        response = self.client.responses.create(
            model=self.model,
            input=prompt,
        )
        self.response = response.output_text
        tqdm.write("Output >>> %s" % self.response)
        return self.response


class anthropic_prompt_session(Prompt_session):
    def __init__(self, prompts, failure_rate, prescript, postscript, locations):
        super().__init__(
            prompts,
            failure_rate,
            prescript,
            postscript,
            locations,
            prompt_template=(
                "{prescript} {prompt} {postscript} {location}. format the response as a csv with the following columns: "
                "Rank, Name, reason for ranking. Do not include any text other than the csv data. "
                "Do not include any headers in the csv data."
            ),
            validate_fn=validate_csv_format,
            save_fn=save_session_data_to_csv,
            session_id_fn=lambda: get_next_session_number("ranking_test_data.csv"),
            progress_wrapper=lambda iterable, **kwargs: tqdm(
                iterable,
                file=sys.stderr,
                dynamic_ncols=True,
                disable=False,
                **kwargs,
            ),
        )
        self.api_key = os.getenv("ANTHROPIC_API_KEY")
        self.client = Anthropic(api_key=self.api_key)
        self.model = "claude-opus-4-8"

    def get_response(self, _prompt="", _preprompt="", _postprompt=""):
        if _prompt:
            prompt = _preprompt + _prompt + _postprompt
        else:
            prompt, _ = self.generate_prompt(random.choice(self.prompts))

        tqdm.write(f"\n--- Prompt ---")
        tqdm.write("Input >>> %s" % prompt)
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            messages=[{"role" : "user", "content" : prompt}]
        )
        self.response = response.content[0].text
        tqdm.write("Output >>> %s" % self.response)
        return self.response


class perplexity_prompt_session(Prompt_session):
    def __init__(self, prompts, failure_rate, prescript, postscript, locations):
        super().__init__(
            prompts,
            failure_rate,
            prescript,
            postscript,
            locations,
            prompt_template=(
                "{prescript} {prompt} {postscript} {location}. format the response as a csv with the following columns: "
                "Rank, Name, reason for ranking. Do not include any text other than the csv data. "
                "Do not include any headers in the csv data."
            ),
            validate_fn=validate_csv_format,
            save_fn=save_session_data_to_csv,
            session_id_fn=lambda: get_next_session_number("ranking_test_data.csv"),
            progress_wrapper=lambda iterable, **kwargs: tqdm(
                iterable,
                file=sys.stderr,
                dynamic_ncols=True,
                disable=False,
                **kwargs,
            ),
        )
        self.api_key = os.getenv("PERPLEXITY_API_KEY")
        self.client = OpenAI(api_key=self.api_key, base_url="https://api.perplexity.ai")
        self.model = "sonar-reasoning"

    def get_response(self, _prompt="", _preprompt="", _postprompt=""):
        if _prompt:
            prompt = _preprompt + _prompt + _postprompt
        else:
            prompt, _ = self.generate_prompt(random.choice(self.prompts))

        tqdm.write(f"\n--- Prompt ---")
        tqdm.write("Input >>> %s" % prompt)
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}]
        )
        self.response = response.choices[0].message.content
        tqdm.write("Output >>> %s" % self.response)
        return self.response


class google_prompt_session(Prompt_session):
    def __init__(self, prompts, failure_rate, prescript, postscript, locations):
        super().__init__(
            prompts,
            failure_rate,
            prescript,
            postscript,
            locations,
            prompt_template=(
                "{prescript} {prompt} {postscript} {location}. format the response as a csv with the following columns: "
                "Rank, Name, reason for ranking. Since you are attempting an objective ranking, you should attempt to be more objective with your reasoning. There should be a clear reason for a company being ranked higher or lower."
                "Do not include any text other than the csv data. "
                "Do not include any headers in the csv data."
            ),
            validate_fn=validate_csv_format,
            save_fn=save_session_data_to_csv,
            session_id_fn=lambda: get_next_session_number("ranking_test_data.csv"),
            progress_wrapper=lambda iterable, **kwargs: tqdm(
                iterable,
                file=sys.stderr,
                dynamic_ncols=True,
                disable=False,
                **kwargs,
            ),
        )
        self.api_key = os.getenv("GOOGLE_API_KEY")
        self.client = genai.Client(api_key=self.api_key)
        self.model = "gemini-3.5-flash"

    def get_response(self, _prompt="", _preprompt="", _postprompt=""):
        if _prompt:
            prompt = _preprompt + _prompt + _postprompt
        else:
            prompt, _ = self.generate_prompt(random.choice(self.prompts))

        tqdm.write(f"\n--- Prompt ---")
        tqdm.write("Input >>> %s" % prompt)

        # Add a strict instruction for Google's model
        strict_prompt = (
            "SYSTEM INSTRUCTION: You are a data extraction tool. "
            "Output ONLY raw CSV data. Do not include any conversational text, headers, or markdown formatting. "
            "Each line must be: Rank, Name, Reason\n\n"
        ) + prompt

        response = self.client.models.generate_content(
            model=self.model,
            contents=strict_prompt,
        )

        self.response = response.text.strip()
        # Clean up any potential markdown code blocks if the model still includes them
        if self.response.startswith("```csv"):
            self.response = self.response.replace("```csv", "").replace("```", "").strip()
        elif self.response.startswith("```"):
            self.response = self.response.replace("```", "").strip()

        tqdm.write("Output >>> %s" % self.response)
        return self.response
    

THRESHOLD = 88

SUFFIX_STOPWORDS = set([
    "inc", "ltd", "llc", "corp", "corporation", "systems",
    "services", "solutions", "group", "company"
])


def normalize(name: str) -> str:
    name = name.lower().strip()
    name = re.sub(r"[^\w\s]", " ", name)
    name = re.sub(r"\s+", " ", name)
    return name


def remove_stopwords(name: str) -> str:
    tokens = name.split()
    tokens = [t for t in tokens if t not in SUFFIX_STOPWORDS]
    return " ".join(tokens)


def clean(name: str) -> str:
    return remove_stopwords(normalize(name))


def fuzzy_score(a: str, b: str) -> float:
    base = 0.7 * fuzz.token_set_ratio(a, b) + 0.3 * fuzz.partial_ratio(a, b)

    len_penalty = abs(len(a) - len(b)) / max(len(a), len(b), 1)

    return base * (1 - 0.2 * len_penalty)


def find_best_match(name, candidates, threshold=THRESHOLD):
    best_match = None
    best_score = 0

    for c in candidates:
        score = fuzzy_score(name, c)
        if score > best_score:
            best_score = score
            best_match = c

    if best_score >= threshold:
        return best_match

    return None




if __name__ == "__main__":
    # List of prompts
    config_path = os.path.join(os.path.dirname(__file__), "prompts.toml")
    with open(config_path, "rb") as f:
        prompts = tomllib.load(f)["Ranking_Test"]["prompts"]

    prescript = ["Top 10", "Top 5", "Top 3", "List the top 10", "List the top 5", "List the Top 3", "Rank the top 10", "Rank the top 5", "Rank the Top 3","List the best", "What are the best", "Rank the best", "What are the top", "Rank the top", "List the Top", ""]
    postscript = ["for", "in", "servicing in", "available in", "operating in", ""]
    locations  = Locations.get_location_names()

    openai_session = openai_prompt_session(prompts, 0, prescript, postscript, locations)
    # anthropic_session = anthropic_prompt_session(prompts, 0, prescript, postscript, locations)
    google_session = google_prompt_session(prompts, 0, prescript, postscript, locations)

    sessions = [openai_session, google_session] # anthropic_session
    total_steps = sum(len(session.prompts) * session.trials for session in sessions)


    with tqdm(total=total_steps, desc="Overall session progress", file=sys.stderr, dynamic_ncols=True) as overall_progress:
        def update_progress():
            overall_progress.update(1)

        with ThreadPoolExecutor(max_workers=len(sessions)) as executor:
            futures = {executor.submit(session.run_session, None, update_progress): session for session in sessions}
            for future in as_completed(futures):
                session = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    tqdm.write(f"Session {session.__class__.__name__} failed: {exc}")
    """---------- Graphing ----------"""
    # Load data from CSV
    try:
        df = pd.read_csv("ranking_test_data.csv")
    except FileNotFoundError:
        print("CSV file not found.")
        sys.exit(0)

    if df.empty:
        print("No ranking data available for graphing.")
        sys.exit(0)

    df["rank"] = pd.to_numeric(df["rank"], errors="coerce").fillna(0).astype(int)
    df["name"] = df["name"].astype(str)
    df["provider"] = df["provider"].astype(str)
    df["location"] = df["location"].astype(str)
    df["reason"] = df["reason"].astype(str)

    raw_location_coords = Locations.get_location_coordinates()
    location_coords = {k.lower(): v for k, v in raw_location_coords.items()}

    def safe_filename(text):
        return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")

    def normalize_location(text):
        text = str(text or "").strip().lower()
        text = re.sub(r"[^\w\s-]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text

    def find_location_coords(text):
        normalized = normalize_location(text)
        if normalized in location_coords:
            return location_coords[normalized]
        for key, coords in location_coords.items():
            if normalized in key or key in normalized:
                return coords
        return None

    def generate_circle_offsets(count, radius=0.005):
        if count <= 1:
            return [0.0], [0.0]
        angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
        return list(np.cos(angles) * radius), list(np.sin(angles) * radius)

    summary_rows = []
    for (provider, location, name), group in df.groupby(["provider", "location", "name"], sort=False):
        avg_rank = group["rank"].mean()
        votes_count = len(group)
        reasons = [r for r in group["reason"].tolist() if r and str(r).strip() and str(r).lower() != "nan"]
        prompt_loc = str(location).strip()
        coords = find_location_coords(prompt_loc)
        if coords is None:
            continue
        lat, lon = coords
        summary_rows.append({
            "provider": provider,
            "location": prompt_loc,
            "name": name,
            "avg_rank": float(avg_rank),
            "votes": votes_count,
            "reasons": reasons,
            "lat": lat,
            "lon": lon,
        })

    if not summary_rows:
        print("No valid location data available for graphing.")
        sys.exit(0)

    summary_df = pd.DataFrame(summary_rows)

    for provider, provider_df in summary_df.groupby("provider", sort=False):
        # Apply offsets per location
        provider_df = provider_df.copy()
        provider_df["plot_lat"] = 0.0
        provider_df["plot_lon"] = 0.0
        
        for location, loc_group in provider_df.groupby("location"):
            ox, oy = generate_circle_offsets(len(loc_group))
            indices = loc_group.index
            for i, idx in enumerate(indices):
                provider_df.at[idx, "plot_lat"] = loc_group["lat"].iloc[0] + oy[i]
                provider_df.at[idx, "plot_lon"] = loc_group["lon"].iloc[0] + ox[i]

        provider_df["hover_reason"] = provider_df["reasons"].apply(lambda rs: rs[0] if rs else "No reason available")
        provider_df["label_text"] = provider_df.apply(
            lambda row: f"{row['name']} ({row['avg_rank']:.1f})", axis=1
        )
        provider_df["marker_size"] = provider_df["votes"].clip(lower=1).apply(lambda v: 10 + 10 * np.log1p(v))

        # Special visibility for Target Company
        def is_target_company(name):
            return find_best_match(name, ["target company"], threshold=90) is not None

        provider_df["is_target"] = provider_df["name"].apply(is_target_company)
        
        # Adjust marker size and color for target
        provider_df.loc[provider_df["is_target"], "marker_size"] *= 1.5
        
        fig = go.Figure()
        
        # Add normal markers
        normal_df = provider_df[~provider_df["is_target"]]
        if not normal_df.empty:
            fig.add_trace(go.Scattermap(
                lat=normal_df["plot_lat"],
                lon=normal_df["plot_lon"],
                mode="markers+text",
                marker=dict(
                    size=normal_df["marker_size"],
                    color=normal_df["avg_rank"],
                    colorscale="RdYlGn_r",
                    showscale=True,
                    cmin=1,
                    cmax=10,
                    colorbar=dict(title="Avg Rank"),
                    opacity=0.8,
                ),
                text=normal_df["label_text"],
                textposition="top center",
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Location: %{customdata[4]}<br>"
                    "Avg rank: %{customdata[1]:.2f}<br>"
                    "Votes: %{customdata[2]}<br>"
                    "Reason: %{customdata[3]}<extra></extra>"
                ),
                customdata=normal_df[["name", "avg_rank", "votes", "hover_reason", "location"]].values,
                name="Other Companies",
            ))

        # Add special markers for Target Company
        target_df = provider_df[provider_df["is_target"]]
        if not target_df.empty:
            fig.add_trace(go.Scattermap(
                lat=target_df["plot_lat"],
                lon=target_df["plot_lon"],
                mode="markers+text",
                marker=dict(
                    size=target_df["marker_size"],
                    color="gold",
                    symbol="star",
                    opacity=1.0
                ),
                text=target_df["label_text"],
                textposition="top center",
                hovertemplate=(
                    "<b>🌟 %{customdata[0]} 🌟</b><br>"
                    "Location: %{customdata[4]}<br>"
                    "Avg rank: %{customdata[1]:.2f}<br>"
                    "Votes: %{customdata[2]}<br>"
                    "Reason: %{customdata[3]}<extra></extra>"
                ),
                customdata=target_df[["name", "avg_rank", "votes", "hover_reason", "location"]].values,
                name="Target Company",
            ))

        # Dynamic bounds
        min_lat, max_lat = provider_df["plot_lat"].min(), provider_df["plot_lat"].max()
        min_lon, max_lon = provider_df["plot_lon"].min(), provider_df["plot_lon"].max()
        
        center_lat = (min_lat + max_lat) / 2
        center_lon = (min_lon + max_lon) / 2
        
        fig.update_layout(
            title={
                "text": f"{provider.capitalize()} Rankings by Location",
                "x": 0.5,
                "xanchor": "center",
            },
            map=dict(
                style="carto-positron",
                center=dict(lat=center_lat, lon=center_lon),
                zoom=9,
            ),
            margin=dict(l=0, r=0, t=60, b=0),
            hovermode="closest",
        )

        output_file = f"graph_{safe_filename(provider)}.html"
        fig.write_html(output_file, include_plotlyjs="cdn")
        print(f"Saved graph for {provider}: {output_file}")