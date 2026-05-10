from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

REQUIRED_FEATURE_CATEGORIES = (
    "attacking_routes",
    "defensive_weaknesses",
    "pressing_vs_press_resistance",
    "transition_risk",
    "set_pieces",
    "availability_injuries",
    "player_form_role_fit",
    "bench_game_state",
    "manager_coaching_disruption",
    "motivation_schedule_fatigue",
    "market_maturity_liquidity",
    "variance_environment",
    "double_counting_risk",
)

FeatureCategory = Literal[
    "attacking_routes",
    "defensive_weaknesses",
    "pressing_vs_press_resistance",
    "transition_risk",
    "set_pieces",
    "availability_injuries",
    "player_form_role_fit",
    "bench_game_state",
    "manager_coaching_disruption",
    "motivation_schedule_fatigue",
    "market_maturity_liquidity",
    "variance_environment",
    "double_counting_risk",
]


class MarketOdds(BaseModel):
    home_american: float
    draw_american: float
    away_american: float


class MarketProbabilities(BaseModel):
    home: float = Field(ge=0.0, le=1.0)
    draw: float = Field(ge=0.0, le=1.0)
    away: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def probabilities_sum_to_one(self) -> "MarketProbabilities":
        total = self.home + self.draw + self.away
        if abs(total - 1.0) > 0.01:
            raise ValueError(f"Probabilities must sum approximately to 1.0; got {total:.6f}.")
        if abs(total - 1.0) > 1e-9:
            self.home = self.home / total
            self.draw = self.draw / total
            self.away = self.away / total
        return self

    def as_dict(self) -> dict[str, float]:
        return {"home": self.home, "draw": self.draw, "away": self.away}


class Driver(BaseModel):
    feature: str
    side_helped: Literal["home", "draw", "away", "over", "under", "none"]
    probability_impact: float
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str


class SourceSummary(BaseModel):
    title: str | None = None
    url: str | None = None
    date: str | None = None
    source_quality_score: float = Field(default=0.5, ge=0.0, le=1.0)
    recency_score: float = Field(default=0.5, ge=0.0, le=1.0)
    summary: str


class ResearchDossier(BaseModel):
    model_config = ConfigDict(extra="forbid")

    match_name: str
    home_team: str
    away_team: str
    competition: str
    match_date: str | None = None
    market_odds: MarketOdds
    market_no_vig: MarketProbabilities
    source_summaries: list[SourceSummary]
    source_warnings: list[str] = Field(default_factory=list)
    lineup_confidence: float = Field(ge=0.0, le=1.0)
    injury_confidence: float = Field(ge=0.0, le=1.0)
    research_confidence: float = Field(ge=0.0, le=1.0)
    odds_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    confirmed_or_probable_lineups: str
    injuries_suspensions: str
    team_motivation: str
    recent_form: str
    tactical_notes: str
    set_piece_notes: str
    pressing_notes: str
    transition_notes: str
    bench_notes: str
    manager_coaching_notes: str
    uncertainty_flags: list[str]
    raw_research_notes: str


class PlayerImpact(BaseModel):
    player: str
    team: str
    expected_status: Literal["starter", "bench", "out", "doubtful", "unknown"]
    role: str
    recent_form: Literal["elite", "good", "average", "poor", "unknown"]
    fitness_minutes_risk: float = Field(ge=0.0, le=1.0)
    role_importance: float = Field(ge=0.0, le=1.0)
    matchup_relevance: float = Field(ge=0.0, le=1.0)
    positive_impact: str
    risk_or_downgrade: str


class FeatureAssessment(BaseModel):
    category: FeatureCategory
    edge_side: Literal["home", "away", "draw", "none"]
    probability_impact: float
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str


class PriceMath(BaseModel):
    listed_break_even_home: float = Field(ge=0.0, le=1.0)
    listed_break_even_draw: float = Field(ge=0.0, le=1.0)
    listed_break_even_away: float = Field(ge=0.0, le=1.0)
    fair_american_home: float
    fair_american_draw: float
    fair_american_away: float
    ev_home_at_listed_odds: float
    ev_draw_at_listed_odds: float
    ev_away_at_listed_odds: float
    minimum_acceptable_odds_for_recommended_side: float | None


class WebMatchCandidate(BaseModel):
    match_name: str
    home_team: str
    away_team: str
    league: str
    country: str | None = None
    kickoff_time_local: str | None = None
    kickoff_time_utc: str | None = None
    fixture_status: Literal["scheduled", "postponed", "unknown"]
    kickoff_status: Literal["upcoming", "live", "finished", "unknown"] = "unknown"
    exclude_reason: str | None = None
    source_urls: list[str] = Field(default_factory=list)
    fixture_confidence: float = Field(ge=0.0, le=1.0)
    notes: str = ""


class WebSlate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slate_date: str
    generated_at_utc: str
    current_time_utc: str = ""
    leagues_requested: list[str]
    matches: list[WebMatchCandidate]
    excluded_matches: list[WebMatchCandidate] = Field(default_factory=list)
    source_summaries: list[SourceSummary] = Field(default_factory=list)
    slate_confidence: float = Field(ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)


class WebOddsSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    match_name: str
    home_team: str
    away_team: str
    league: str
    odds_timestamp_utc: str
    home_american: float | None = None
    draw_american: float | None = None
    away_american: float | None = None
    odds_format_original: str
    source_summaries: list[SourceSummary] = Field(default_factory=list)
    source_urls: list[str] = Field(default_factory=list)
    bookmaker_or_site: str | None = None
    odds_confidence: float = Field(ge=0.0, le=1.0)
    odds_recency_score: float = Field(ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)
    all_found_prices_json: str = "{}"

    def has_complete_1x2(self) -> bool:
        return self.home_american is not None and self.draw_american is not None and self.away_american is not None


class MatchPacketOdds(BaseModel):
    home_american: float | None = None
    draw_american: float | None = None
    away_american: float | None = None
    odds_format_original: str
    bookmaker_or_site: str | None = None
    odds_confidence: float = Field(ge=0.0, le=1.0)
    odds_recency_score: float = Field(ge=0.0, le=1.0)
    all_found_prices_json: str = "{}"
    warnings: list[str] = Field(default_factory=list)

    def has_complete_1x2(self) -> bool:
        return self.home_american is not None and self.draw_american is not None and self.away_american is not None


class MatchPacketTeamResearch(BaseModel):
    source_summaries: list[SourceSummary] = Field(default_factory=list)
    injuries_suspensions: str
    confirmed_or_probable_lineups: str
    lineup_confidence: float = Field(ge=0.0, le=1.0)
    injury_confidence: float = Field(ge=0.0, le=1.0)
    team_motivation: str
    recent_form: str
    tactical_notes: str
    set_piece_notes: str
    pressing_notes: str
    transition_notes: str
    bench_notes: str
    manager_coaching_notes: str
    research_confidence: float = Field(ge=0.0, le=1.0)
    source_warnings: list[str] = Field(default_factory=list)
    uncertainty_flags: list[str] = Field(default_factory=list)


class SkipRecommendation(BaseModel):
    should_skip: bool
    reason: str


class MatchPacketResearch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    match_name: str
    home_team: str
    away_team: str
    league: str
    kickoff_time_utc: str | None = None
    fixture_confidence: float = Field(ge=0.0, le=1.0)
    odds: MatchPacketOdds
    research: MatchPacketTeamResearch
    skip_recommendation: SkipRecommendation


class ScanDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    match_name: str
    home_team: str
    away_team: str
    league: str
    should_full_handicap: bool
    reason: str
    data_quality: Literal["low", "medium", "high"]
    possible_edge_side: Literal["home", "draw", "away", "none"]
    estimated_edge_band: Literal["none", "small", "medium", "large"]
    confidence: float = Field(ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)

    def is_shortlisted(self) -> bool:
        return (
            self.should_full_handicap
            and self.data_quality in {"medium", "high"}
            and self.possible_edge_side != "none"
            and self.confidence >= 0.50
            and self.estimated_edge_band in {"small", "medium", "large"}
        )


class HandicapOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    match_name: str
    home_team: str
    away_team: str
    market_no_vig: MarketProbabilities
    fair_probabilities: MarketProbabilities
    edge_home: float
    edge_draw: float
    edge_away: float
    player_impacts: list[PlayerImpact]
    feature_checklist: list[FeatureAssessment]
    price_math: PriceMath
    recommended_bet: str
    bet_size: Literal["none", "small", "medium", "large"]
    confidence: float = Field(ge=0.0, le=1.0)
    variance_level: Literal["low", "medium", "high", "extreme"]
    league_liquidity_level: Literal["elite", "high", "medium", "low", "unknown"] = "unknown"
    main_drivers: list[Driver]
    anti_thesis: list[str]
    double_counting_warning: str
    what_would_change_my_mind: list[str]
    notes_for_tracking: str

    @model_validator(mode="after")
    def edges_match_probabilities(self) -> "HandicapOutput":
        self.edge_home = self.fair_probabilities.home - self.market_no_vig.home
        self.edge_draw = self.fair_probabilities.draw - self.market_no_vig.draw
        self.edge_away = self.fair_probabilities.away - self.market_no_vig.away
        return self

    @model_validator(mode="after")
    def feature_checklist_has_required_categories(self) -> "HandicapOutput":
        categories = [assessment.category for assessment in self.feature_checklist]
        required = set(REQUIRED_FEATURE_CATEGORIES)
        seen = set(categories)
        if seen != required or len(categories) != len(REQUIRED_FEATURE_CATEGORIES):
            missing = sorted(required - seen)
            duplicates = sorted({category for category in categories if categories.count(category) > 1})
            extras = sorted(seen - required)
            details = []
            if missing:
                details.append(f"missing={missing}")
            if duplicates:
                details.append(f"duplicates={duplicates}")
            if extras:
                details.append(f"extras={extras}")
            raise ValueError("Feature checklist must contain each required category exactly once: " + ", ".join(details))
        return self
