
import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  BarChart3,
  BrainCircuit,
  CalendarDays,
  ChevronDown,
  CircleHelp,
  LayoutDashboard,
  RefreshCw,
  Settings,
  ShieldCheck,
  Target,
  Trophy,
  Users,
  Zap,
  Search,
  ChevronLeft,
  ChevronRight,
} from "lucide-react";

const API = "http://127.0.0.1:8000";

const TEAM_STYLES = [
  { name: "Chennai Super Kings", short: "CSK", color: "#f5c542" },
  { name: "Mumbai Indians", short: "MI", color: "#3998ff" },
  { name: "Royal Challengers Bengaluru", short: "RCB", color: "#ef4444" },
  { name: "Kolkata Knight Riders", short: "KKR", color: "#a78bfa" },
  { name: "Sunrisers Hyderabad", short: "SRH", color: "#fb923c" },
  { name: "Rajasthan Royals", short: "RR", color: "#ec4899" },
  { name: "Delhi Capitals", short: "DC", color: "#60a5fa" },
  { name: "Punjab Kings", short: "PBKS", color: "#f87171" },
  { name: "Gujarat Titans", short: "GT", color: "#94a3b8" },
  { name: "Lucknow Super Giants", short: "LSG", color: "#38bdf8" },
];

const NAV_LINKS = [
  { label: "Overview", icon: LayoutDashboard },
  { label: "Match Prediction", icon: BrainCircuit },
  { label: "Team Analysis", icon: Users },
  { label: "Team Selection", icon: Trophy },
  { label: "Statistics", icon: BarChart3 },
  { label: "Match History", icon: CalendarDays },
];

const cardClass =
  "rounded-2xl border border-white/10 bg-[#111c30] p-5 md:p-6";

const inputClass =
  "w-full rounded-xl border border-white/10 bg-[#0b1425] p-3 text-sm text-white outline-none focus:border-blue-400";

function getTeamStyle(name) {
  return (
    TEAM_STYLES.find((team) => team.name === name) || {
      short: String(name || "IPL")
        .split(" ")
        .map((word) => word[0])
        .join("")
        .slice(0, 3)
        .toUpperCase(),
      color: "#60a5fa",
    }
  );
}

function formatNumber(value) {
  if (value === null || value === undefined || value === "") return "—";
  return Number(value).toLocaleString("en-IN");
}

function formatPercent(value) {
  if (value === null || value === undefined || value === "") return "—";
  return `${Number(value).toFixed(2)}%`;
}

function getErrorMessage(error) {
  return error?.message || "Something went wrong while loading the data.";
}

function PageHeading({ eyebrow, title, description, action }) {
  return (
    <div className="mb-6 flex flex-wrap items-start justify-between gap-4">
      <div>
        <p className="text-xs font-semibold uppercase tracking-[2px] text-blue-400">
          {eyebrow}
        </p>
        <h1 className="mt-2 text-2xl font-black md:text-3xl">{title}</h1>
        {description && (
          <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-400">
            {description}
          </p>
        )}
      </div>
      {action}
    </div>
  );
}

function StatCard({ label, value, detail, icon: Icon, color = "blue" }) {
  const colors = {
    blue: "bg-blue-400/10 text-blue-300",
    purple: "bg-purple-400/10 text-purple-300",
    amber: "bg-amber-400/10 text-amber-300",
    green: "bg-emerald-400/10 text-emerald-300",
    red: "bg-red-400/10 text-red-300",
  };

  return (
    <div className={cardClass}>
      <div className="flex items-center justify-between gap-3">
        <p className="text-sm text-slate-400">{label}</p>
        <div className={`rounded-xl p-2 ${colors[color] || colors.blue}`}>
          <Icon size={19} />
        </div>
      </div>
      <h3 className="mt-4 text-3xl font-black tracking-tight">{value}</h3>
      <p className="mt-2 text-xs text-slate-500">{detail}</p>
    </div>
  );
}

function LoadingState({ message = "Loading data..." }) {
  return (
    <div className={`${cardClass} flex items-center gap-3 text-sm text-slate-400`}>
      <RefreshCw size={18} className="animate-spin text-blue-400" />
      {message}
    </div>
  );
}

function ErrorState({ message, onRetry }) {
  return (
    <div className="rounded-2xl border border-red-400/20 bg-red-400/5 p-5">
      <p className="text-sm text-red-300">{message}</p>
      {onRetry && (
        <button
          onClick={onRetry}
          className="mt-3 rounded-lg bg-red-400/10 px-4 py-2 text-xs font-semibold text-red-200 hover:bg-red-400/20"
        >
          Try again
        </button>
      )}
    </div>
  );
}

function EmptyState({ message = "No records available." }) {
  return (
    <div className="rounded-xl border border-dashed border-white/10 p-8 text-center text-sm text-slate-500">
      {message}
    </div>
  );
}

function Sidebar({ backendOnline, activePage, onNavigate }) {
  return (
    <aside className="fixed inset-y-0 left-0 z-20 hidden w-64 flex-col border-r border-white/10 bg-[#0c1425] p-5 lg:flex">
      <div className="mb-12 flex items-center gap-3">
        <div className="rounded-xl bg-blue-500 p-2.5">
          <Activity size={23} />
        </div>
        <div>
          <h1 className="text-lg font-black tracking-wide">
            IPL<span className="text-blue-400">ANALYTICS</span>
          </h1>
          <p className="text-[10px] tracking-[3px] text-slate-500">
            INTELLIGENCE PLATFORM
          </p>
        </div>
      </div>

      <p className="mb-4 text-[10px] font-bold uppercase tracking-[2px] text-slate-500">
        Workspace
      </p>

      <nav className="space-y-2">
        {NAV_LINKS.map(({ icon: Icon, label }) => (
          <button
            key={label}
            onClick={() => onNavigate(label)}
            className={`flex w-full items-center gap-3 rounded-xl px-4 py-3 text-left text-sm transition ${
              activePage === label
                ? "bg-blue-500/15 font-semibold text-blue-300 ring-1 ring-blue-400/20"
                : "text-slate-400 hover:bg-white/5 hover:text-white"
            }`}
          >
            <Icon size={18} />
            {label}
          </button>
        ))}
      </nav>

      <div className="mt-auto space-y-2">
        <div className="rounded-2xl border border-blue-400/20 bg-gradient-to-br from-blue-500/15 to-purple-500/10 p-4">
          <BrainCircuit className="mb-3 text-blue-300" size={24} />
          <p className="text-sm font-bold">Hybrid ML Engine</p>
          <p className="mt-1 text-xs leading-5 text-slate-400">
            Decision Tree + KNN prediction system
          </p>
          <div className="mt-3 flex items-center gap-2 text-xs">
            <span
              className={`h-2 w-2 rounded-full ${
                backendOnline ? "bg-emerald-400" : "bg-red-400"
              }`}
            />
            <span
              className={
                backendOnline ? "text-emerald-400" : "text-red-400"
              }
            >
              {backendOnline ? "Backend connected" : "Backend offline"}
            </span>
          </div>
        </div>
        <p className="pt-3 text-center text-[10px] text-slate-600">
          IPL ANALYTICS - PROJECT DASHBOARD
        </p>
      </div>
    </aside>
  );
}


function OverviewPage({ health, availableTeams, onNavigate }) {
  const [statistics, setStatistics] = useState(null);
  const [loadingStats, setLoadingStats] = useState(true);
  const [statsError, setStatsError] = useState("");

  async function loadOverviewStatistics() {
    setLoadingStats(true);
    setStatsError("");

    try {
      const response = await fetch(`${API}/api/statistics`);
      const json = await response.json();

      if (!response.ok) {
        throw new Error(json.detail || "Unable to load overview statistics.");
      }

      setStatistics(json);
    } catch (error) {
      setStatsError(getErrorMessage(error));
    } finally {
      setLoadingStats(false);
    }
  }

  useEffect(() => {
    loadOverviewStatistics();
  }, []);

  const teamWins = Array.isArray(statistics?.team_wins)
    ? statistics.team_wins
    : [];

  const seasonWins = Array.isArray(statistics?.season_wins)
    ? statistics.season_wins
    : [];

  const topPlayers = Array.isArray(statistics?.top_players)
    ? statistics.top_players
    : [];

  const quickActions = [
    {
      title: "Predict a Match",
      description: "Compare two IPL teams using the hybrid ML model.",
      icon: BrainCircuit,
      color: "blue",
      page: "Match Prediction",
    },
    {
      title: "Analyze Teams",
      description: "Explore team performance and win percentages.",
      icon: Users,
      color: "purple",
      page: "Team Analysis",
    },
    {
      title: "View Match History",
      description: "Explore historical IPL matches and results.",
      icon: CalendarDays,
      color: "amber",
      page: "Match History",
    },
  ];

  return (
    <div className="space-y-7">
      {/* HERO */}
      <section className="relative overflow-hidden rounded-3xl border border-blue-400/20 bg-gradient-to-br from-[#142b53] via-[#142044] to-[#241b45] p-7 md:p-10">
        <div className="absolute -right-16 -top-24 h-72 w-72 rounded-full bg-blue-500/20 blur-3xl" />
        <div className="absolute bottom-0 right-1/4 h-40 w-40 rounded-full bg-purple-500/20 blur-3xl" />

        <div className="relative max-w-2xl">
          <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-blue-300/20 bg-blue-300/10 px-3 py-1.5 text-xs font-semibold text-blue-200">
            <Zap size={14} /> MACHINE LEARNING POWERED
          </div>

          <h1 className="text-3xl font-black leading-tight md:text-5xl">
            Predict the Game.
            <br />
            <span className="text-blue-300">Understand the Win.</span>
          </h1>

          <p className="mt-4 max-w-xl text-sm leading-6 text-slate-300 md:text-base">
            Explore historical IPL performance and estimate match win
            probabilities using a hybrid Decision Tree and KNN model.
          </p>

          <button
            onClick={() => onNavigate("Match Prediction")}
            className="mt-7 inline-flex items-center gap-2 rounded-xl bg-blue-500 px-5 py-3 text-sm font-bold shadow-lg shadow-blue-950/50 transition hover:bg-blue-400"
          >
            <BrainCircuit size={17} />
            Explore Match Prediction
          </button>
        </div>

        <div className="relative mt-8 flex items-center gap-3 border-t border-white/10 pt-5 text-xs text-slate-300 md:absolute md:bottom-8 md:right-8 md:mt-0 md:border-0 md:pt-0">
          <ShieldCheck size={17} className="text-emerald-400" />
          Hybrid Decision Tree + KNN architecture
        </div>
      </section>

      {/* KPI CARDS */}
      <section>
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-bold">IPL at a Glance</h2>
            <p className="mt-1 text-xs text-slate-500">
              Historical dataset overview
            </p>
          </div>

          <button
            onClick={loadOverviewStatistics}
            disabled={loadingStats}
            className="flex items-center gap-2 rounded-xl border border-white/10 px-3 py-2 text-xs text-slate-300 transition hover:bg-white/5 disabled:opacity-50"
          >
            <RefreshCw
              size={14}
              className={loadingStats ? "animate-spin" : ""}
            />
            Refresh data
          </button>
        </div>

        {loadingStats ? (
          <LoadingState message="Loading IPL overview statistics..." />
        ) : statsError ? (
          <ErrorState
            message={statsError}
            onRetry={loadOverviewStatistics}
          />
        ) : statistics ? (
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <StatCard
              label="Total Matches"
              value={formatNumber(statistics.total_matches)}
              detail="Historical match records"
              icon={Trophy}
              color="amber"
            />

            <StatCard
              label="Teams"
              value={formatNumber(statistics.total_teams)}
              detail="Teams in the dataset"
              icon={Users}
              color="blue"
            />

            <StatCard
              label="Venues"
              value={formatNumber(statistics.total_venues)}
              detail="Recorded match venues"
              icon={Activity}
              color="purple"
            />

            <StatCard
              label="IPL Seasons"
              value={formatNumber(statistics.seasons)}
              detail="Seasons represented"
              icon={CalendarDays}
              color="green"
            />
          </div>
        ) : (
          <EmptyState message="Overview statistics are unavailable." />
        )}
      </section>

      {/* QUICK ACTIONS */}
      <section>
        <div className="mb-4">
          <h2 className="text-lg font-bold">Quick Actions</h2>
          <p className="mt-1 text-xs text-slate-500">
            Jump directly into the platform's main features
          </p>
        </div>

        <div className="grid gap-4 md:grid-cols-3">
          {quickActions.map((action) => {
            const Icon = action.icon;

            const colorClasses = {
              blue: "bg-blue-400/10 text-blue-300 border-blue-400/20",
              purple: "bg-purple-400/10 text-purple-300 border-purple-400/20",
              amber: "bg-amber-400/10 text-amber-300 border-amber-400/20",
            };

            return (
              <button
                key={action.page}
                onClick={() => onNavigate(action.page)}
                className={`${cardClass} group text-left transition hover:-translate-y-1 hover:border-blue-400/30`}
              >
                <div className="flex items-center justify-between">
                  <div
                    className={`rounded-xl border p-3 ${colorClasses[action.color]}`}
                  >
                    <Icon size={22} />
                  </div>
                  <ChevronRight
                    size={19}
                    className="text-slate-500 transition group-hover:translate-x-1 group-hover:text-blue-300"
                  />
                </div>

                <h3 className="mt-5 font-bold">{action.title}</h3>
                <p className="mt-2 text-xs leading-5 text-slate-400">
                  {action.description}
                </p>
              </button>
            );
          })}
        </div>
      </section>

      

      {/* TOP PLAYERS */}
      <section className={cardClass}>
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-bold">Top Player-of-the-Match Winners</h2>
            <p className="mt-1 text-xs text-slate-500">
              Players with the most recorded match awards
            </p>
          </div>
          <Trophy className="text-amber-300" size={22} />
        </div>

        {loadingStats ? (
          <LoadingState message="Loading player statistics..." />
        ) : topPlayers.length ? (
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
            {topPlayers.slice(0, 5).map((player, index) => (
              <div
                key={player.player || player.name || index}
                className="rounded-xl border border-white/5 bg-white/[0.03] p-4"
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-slate-500">
                    RANK #{index + 1}
                  </span>
                  {index === 0 && (
                    <Trophy size={16} className="text-amber-300" />
                  )}
                </div>

                <h3 className="mt-4 truncate text-sm font-bold">
                  {player.player || player.name || "Unknown"}
                </h3>

                <p className="mt-2 text-2xl font-black text-amber-300">
                  {formatNumber(player.awards ?? player.count)}
                </p>

                <p className="mt-1 text-[10px] text-slate-500">
                  Player of the Match awards
                </p>
              </div>
            ))}
          </div>
        ) : (
          <EmptyState message="No player award statistics available." />
        )}

        <button
          onClick={() => onNavigate("Statistics")}
          className="mt-5 text-xs font-semibold text-blue-300 hover:text-blue-200"
        >
          View player statistics →
        </button>
      </section>

      {/* BACKEND INFORMATION + TEAM EXPLORER */}
      <section className="grid gap-5 xl:grid-cols-2">
        <div className={cardClass}>
          <div className="mb-5 flex items-center justify-between">
            <div>
              <h2 className="font-bold">Backend Information</h2>
              <p className="mt-1 text-xs text-slate-500">
                Current model and dataset status
              </p>
            </div>
            <Activity className="text-blue-300" />
          </div>

          <div className="space-y-4 text-sm">
            <InfoRow label="Model" value="Decision Tree + KNN" />
            <InfoRow label="Voting method" value={health?.voting || "—"} />
            <InfoRow label="Tree weight" value={health?.tree_weight ?? "—"} />
            <InfoRow label="KNN weight" value={health?.knn_weight ?? "—"} />
            <InfoRow
              label="Latest historical match"
              value={health?.latest_historical_match || "—"}
            />
            <InfoRow
              label="Model features"
              value={health?.feature_count ?? "—"}
            />
          </div>
        </div>

        <div className={cardClass}>
          <div className="mb-5 flex items-center justify-between">
            <div>
              <h2 className="font-bold">Team Explorer</h2>
              <p className="mt-1 text-xs text-slate-500">
                Teams available in the historical dataset
              </p>
            </div>
            <ChevronDown size={18} className="text-slate-400" />
          </div>

          <div className="grid gap-3 sm:grid-cols-2">
            {availableTeams.map((name) => {
              const team = getTeamStyle(name);

              return (
                <div
                  key={name}
                  className="flex items-center gap-3 rounded-xl border border-white/5 bg-white/[0.02] p-3"
                >
                  <div
                    className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl text-xs font-black"
                    style={{
                      background: `${team.color}20`,
                      color: team.color,
                    }}
                  >
                    {team.short}
                  </div>
                  <p className="text-xs font-semibold">{name}</p>
                </div>
              );
            })}
          </div>
        </div>
      </section>
{/* HISTORICAL CHARTS */}
      <section>
        <div className="mb-4">
          <h2 className="text-lg font-bold">Historical Performance</h2>
          <p className="mt-1 text-xs text-slate-500">
            Insights calculated from the historical IPL dataset
          </p>
        </div>

        {loadingStats ? (
          <LoadingState message="Preparing historical charts..." />
        ) : statistics ? (
          <div className="grid gap-5 xl:grid-cols-2">
            <div className={cardClass}>
              <div className="mb-5 flex items-center justify-between">
                <div>
                  <h3 className="font-bold">Team-wise Wins</h3>
                  <p className="mt-1 text-xs text-slate-500">
                    Matches won by each team
                  </p>
                </div>
                <Trophy className="text-amber-300" size={20} />
              </div>

              {teamWins.length ? (
                <HorizontalBars
                  items={teamWins.slice(0, 10)}
                  labelKeys={["team", "name"]}
                  valueKeys={["wins", "count"]}
                />
              ) : (
                <EmptyState message="No team win statistics available." />
              )}

              <button
                onClick={() => onNavigate("Statistics")}
                className="mt-5 text-xs font-semibold text-blue-300 hover:text-blue-200"
              >
                View all statistics →
              </button>
            </div>

            <div className={cardClass}>
              <div className="mb-5 flex items-center justify-between">
                <div>
                  <h3 className="font-bold">Season-wise Wins</h3>
                  <p className="mt-1 text-xs text-slate-500">
                    Historical winning trends by season
                  </p>
                </div>
                <BarChart3 className="text-blue-300" size={20} />
              </div>

              {seasonWins.length ? (
                <HorizontalBars
                  items={seasonWins.slice(-10)}
                  labelKeys={["season", "year"]}
                  valueKeys={["wins", "count"]}
                />
              ) : (
                <EmptyState message="No season statistics available." />
              )}

              <button
                onClick={() => onNavigate("Statistics")}
                className="mt-5 text-xs font-semibold text-blue-300 hover:text-blue-200"
              >
                Explore IPL statistics →
              </button>
            </div>
          </div>
        ) : (
          <EmptyState message="Historical performance data is unavailable." />
        )}
      </section>
      <footer className="flex flex-col justify-between gap-2 border-t border-white/10 py-5 text-xs text-slate-600 sm:flex-row">
        <span>IPL Analytics — Machine Learning Project</span>
        <span className="flex items-center gap-2">
          <CircleHelp size={13} />
          Hybrid prediction powered by historical IPL data
        </span>
      </footer>
    </div>
  );
}


function InfoRow({ label, value }) {
  return (
    <div className="flex justify-between gap-3">
      <span className="text-slate-400">{label}</span>
      <span className="text-right">{value}</span>
    </div>
  );
}

function MatchPredictionPage({
  backendOnline,
  availableTeams,
  venues,
  team1,
  setTeam1,
  team2,
  setTeam2,
  venue,
  setVenue,
  matchDate,
  setMatchDate,
  result,
  error,
  loading,
  onPredict,
}) {
  const teamColor = (name) => getTeamStyle(name).color;

  return (
    <div>
      <PageHeading
        eyebrow="Prediction Engine"
        title="Match Prediction"
        description="Generate a match win probability estimate using the trained hybrid Decision Tree and KNN model."
      />

      <section className="grid gap-5 xl:grid-cols-3">
        <div className={`${cardClass} xl:col-span-2`}>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-bold">Match Win Probability</h2>
              <p className="mt-1 text-xs text-slate-500">
                Configure the teams, venue and match date
              </p>
            </div>
            <span className="rounded-lg bg-blue-500/10 px-3 py-1.5 text-xs text-blue-300">
              Pre-toss model
            </span>
          </div>

          <form onSubmit={onPredict} className="mt-6 space-y-4">
            <div className="grid gap-4 md:grid-cols-2">
              <label className="block text-sm">
                <span className="mb-2 block text-slate-400">Team 1</span>
                <select
                  value={team1}
                  onChange={(event) => setTeam1(event.target.value)}
                  required
                  className={inputClass}
                >
                  {availableTeams.map((team) => (
                    <option key={team} value={team}>
                      {team}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block text-sm">
                <span className="mb-2 block text-slate-400">Team 2</span>
                <select
                  value={team2}
                  onChange={(event) => setTeam2(event.target.value)}
                  required
                  className={inputClass}
                >
                  {availableTeams.map((team) => (
                    <option key={team} value={team}>
                      {team}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block text-sm">
                <span className="mb-2 block text-slate-400">Match Venue</span>
                <select
                  value={venue}
                  onChange={(event) => setVenue(event.target.value)}
                  required
                  className={inputClass}
                >
                  {venues.map((item) => (
                    <option key={item} value={item}>
                      {item}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block text-sm">
                <span className="mb-2 block text-slate-400">Match Date</span>
                <input
                  type="date"
                  value={matchDate}
                  min="2024-05-27"
                  onChange={(event) => setMatchDate(event.target.value)}
                  required
                  className={inputClass}
                />
              </label>
            </div>

            <button
              type="submit"
              disabled={loading || !backendOnline}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-blue-500 px-5 py-3.5 text-sm font-bold transition hover:bg-blue-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? (
                <>
                  <RefreshCw size={17} className="animate-spin" />
                  Calculating prediction...
                </>
              ) : (
                <>
                  <BrainCircuit size={17} />
                  Generate Hybrid Prediction
                </>
              )}
            </button>
          </form>

          {!backendOnline && (
            <p className="mt-4 rounded-xl border border-red-400/20 bg-red-400/5 p-3 text-sm text-red-300">
              Backend is offline. Start FastAPI on port 8000.
            </p>
          )}

          {error && (
            <p className="mt-4 rounded-xl border border-red-400/20 bg-red-400/5 p-3 text-sm text-red-300">
              {error}
            </p>
          )}

          {result && (
            <div className="mt-6 rounded-2xl border border-emerald-400/20 bg-emerald-400/5 p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="font-bold text-emerald-300">
                  Prediction generated successfully
                </h3>
                <span className="text-xs text-slate-400">{result.date}</span>
              </div>

              <p className="mt-3 text-sm text-slate-300">Predicted winner</p>
              <p className="mt-1 text-2xl font-black">
                {result.predicted_winner}
              </p>

              <div className="mt-5 grid grid-cols-2 gap-4">
                <div className="rounded-xl border border-white/10 bg-[#0b1425] p-4">
                  <p className="text-xs text-slate-400">{result.team1}</p>
                  <p
                    className="mt-2 text-2xl font-black"
                    style={{ color: teamColor(result.team1) }}
                  >
                    {Number(result.team1_probability).toFixed(2)}%
                  </p>
                </div>
                <div className="rounded-xl border border-white/10 bg-[#0b1425] p-4">
                  <p className="text-xs text-slate-400">{result.team2}</p>
                  <p
                    className="mt-2 text-2xl font-black"
                    style={{ color: teamColor(result.team2) }}
                  >
                    {Number(result.team2_probability).toFixed(2)}%
                  </p>
                </div>
              </div>

              <div className="mt-5">
                <div className="mb-2 flex justify-between text-xs text-slate-400">
                  <span>{result.team1}</span>
                  <span>{result.team2}</span>
                </div>
                <div className="flex h-3 overflow-hidden rounded-full bg-white/10">
                  <div
                    className="bg-blue-400 transition-all"
                    style={{
                      width: `${Math.max(
                        0,
                        Math.min(100, Number(result.team1_probability) || 0)
                      )}%`,
                    }}
                  />
                  <div className="flex-1 bg-purple-400" />
                </div>
              </div>

              <div className="mt-5 grid gap-3 sm:grid-cols-3">
                <ModelResult
                  label="Decision Tree"
                  value={result.decision_tree_probability}
                />
                <ModelResult label="KNN" value={result.knn_probability} />
                <ModelResult
                  label="Hybrid"
                  value={result.hybrid_probability}
                  highlight
                />
              </div>

              <p className="mt-4 text-xs leading-5 text-slate-500">
                Model: {result.model} · Voting: soft · Weights: DT{" "}
                {result.tree_weight} : KNN {result.knn_weight}. This is a model
                estimate based on available historical data, not a guaranteed
                match outcome.
              </p>
            </div>
          )}
        </div>

        <div className={cardClass}>
          <h2 className="font-bold">Model Architecture</h2>
          <p className="mt-1 text-xs text-slate-500">
            Hybrid prediction pipeline
          </p>
          <div className="mt-6 space-y-3">
            <div className="rounded-xl border border-blue-400/20 bg-blue-400/10 p-4">
              <div className="flex items-center gap-3">
                <BrainCircuit className="text-blue-300" />
                <span className="font-semibold">Decision Tree</span>
              </div>
              <p className="mt-2 text-xs text-slate-400">
                Rule-based classification model · Weight 3
              </p>
            </div>
            <div className="text-center text-slate-600">+</div>
            <div className="rounded-xl border border-purple-400/20 bg-purple-400/10 p-4">
              <div className="flex items-center gap-3">
                <Target className="text-purple-300" />
                <span className="font-semibold">K-Nearest Neighbors</span>
              </div>
              <p className="mt-2 text-xs text-slate-400">
                Similarity-based classification model · Weight 1
              </p>
            </div>
            <div className="text-center text-slate-600">↓</div>
            <div className="rounded-xl border border-emerald-400/20 bg-emerald-400/10 p-4 text-center">
              <p className="font-bold text-emerald-300">Hybrid Probability</p>
              <p className="mt-1 text-xs text-slate-400">
                Soft weighted model combination
              </p>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}

function ModelResult({ label, value, highlight = false }) {
  return (
    <div className="rounded-lg bg-white/5 p-3">
      <p className="text-xs text-slate-500">{label}</p>
      <p
        className={`mt-1 font-bold ${
          highlight ? "text-emerald-300" : "text-white"
        }`}
      >
        {value === null || value === undefined
          ? "—"
          : `${Number(value).toFixed(2)}%`}
      </p>
    </div>
  );
}

function TeamAnalysisPage({ availableTeams }) {
  const [team, setTeam] = useState("");
  const [opponent, setOpponent] = useState("");
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function loadAnalysis() {
    setLoading(true);
    setError("");
    try {
      const params = new URLSearchParams();
      if (team) params.set("team", team);
      if (opponent) params.set("opponent", opponent);

      const response = await fetch(
        `${API}/api/team-analysis?${params.toString()}`
      );
      const json = await response.json();
      if (!response.ok) {
        throw new Error(json.detail || "Unable to load team analysis.");
      }
      setData(json);
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadAnalysis();
  }, []);

  const records = Array.isArray(data)
    ? data
    : data?.teams || data?.team_analysis || data?.records || [];

  const selectedRecord =
    data && !Array.isArray(data) && !Array.isArray(data.teams) ? data : null;

  return (
    <div>
      <PageHeading
        eyebrow="Team Intelligence"
        title="Team Analysis"
        description="Explore team performance, win percentages, recent form and head-to-head records."
      />

      <div className={`${cardClass} mb-5`}>
        <div className="grid gap-4 md:grid-cols-3">
          <label className="text-sm">
            <span className="mb-2 block text-slate-400">Select team</span>
            <select
              className={inputClass}
              value={team}
              onChange={(event) => setTeam(event.target.value)}
            >
              <option value="">All teams</option>
              {availableTeams.map((item) => (
                <option key={item} value={item}>
                  {item}
                </option>
              ))}
            </select>
          </label>

          <label className="text-sm">
            <span className="mb-2 block text-slate-400">
              Compare with opponent
            </span>
            <select
              className={inputClass}
              value={opponent}
              onChange={(event) => setOpponent(event.target.value)}
            >
              <option value="">No opponent selected</option>
              {availableTeams
                .filter((item) => item !== team)
                .map((item) => (
                  <option key={item} value={item}>
                    {item}
                  </option>
                ))}
            </select>
          </label>

          <div className="flex items-end">
            <button
              onClick={loadAnalysis}
              disabled={loading}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-blue-500 px-4 py-3 text-sm font-bold hover:bg-blue-400 disabled:opacity-50"
            >
              <Search size={17} /> Analyze Team
            </button>
          </div>
        </div>
      </div>

      {loading && <LoadingState message="Analyzing team performance..." />}
      {error && <ErrorState message={error} onRetry={loadAnalysis} />}

      {!loading && !error && (
        <>
          {selectedRecord && (
            <div className="mb-5 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <StatCard
                label="Matches"
                value={formatNumber(selectedRecord.matches)}
                detail="Matches played"
                icon={CalendarDays}
              />
              <StatCard
                label="Wins"
                value={formatNumber(selectedRecord.wins)}
                detail="Matches won"
                icon={Trophy}
                color="green"
              />
              <StatCard
                label="Losses"
                value={formatNumber(selectedRecord.losses)}
                detail="Matches lost"
                icon={Activity}
                color="red"
              />
              <StatCard
                label="Win Percentage"
                value={formatPercent(selectedRecord.win_percentage)}
                detail="Overall win rate"
                icon={Target}
                color="purple"
              />
            </div>
          )}

          {data?.head_to_head && (
            <div className={`${cardClass} mb-5`}>
              <h2 className="mb-4 font-bold">Head-to-Head Comparison</h2>
              <div className="grid gap-4 sm:grid-cols-3">
                <StatCard
                  label="Meetings"
                  value={formatNumber(data.head_to_head.matches)}
                  detail="Matches between selected teams"
                  icon={CalendarDays}
                />
                <StatCard
                  label="Selected Team Wins"
                  value={formatNumber(data.head_to_head.team_wins)}
                  detail={team || "Selected team"}
                  icon={Trophy}
                  color="green"
                />
                <StatCard
                  label="Opponent Wins"
                  value={formatNumber(data.head_to_head.opponent_wins)}
                  detail={opponent || "Opponent"}
                  icon={Target}
                  color="purple"
                />
              </div>
            </div>
          )}

          {records.length > 0 ? (
            <div className={cardClass}>
              <h2 className="mb-4 font-bold">Team Performance Records</h2>
              <div className="overflow-x-auto">
                <table className="w-full min-w-[650px] text-left text-sm">
                  <thead className="border-b border-white/10 text-xs text-slate-500">
                    <tr>
                      <th className="px-3 py-3">Team</th>
                      <th className="px-3 py-3">Matches</th>
                      <th className="px-3 py-3">Wins</th>
                      <th className="px-3 py-3">Losses</th>
                      <th className="px-3 py-3">Win %</th>
                      <th className="px-3 py-3">Recent Form</th>
                    </tr>
                  </thead>
                  <tbody>
                    {records.map((item, index) => (
                      <tr
                        key={item.team || item.name || index}
                        className="border-b border-white/5 last:border-0"
                      >
                        <td className="px-3 py-4 font-semibold">
                          {item.team || item.name || "—"}
                        </td>
                        <td className="px-3 py-4">
                          {formatNumber(item.matches)}
                        </td>
                        <td className="px-3 py-4 text-emerald-300">
                          {formatNumber(item.wins)}
                        </td>
                        <td className="px-3 py-4 text-red-300">
                          {formatNumber(item.losses)}
                        </td>
                        <td className="px-3 py-4">
                          {formatPercent(item.win_percentage)}
                        </td>
                        <td className="px-3 py-4">
                          <RecentForm form={item.recent_form} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : !selectedRecord ? (
            <EmptyState message="No team analysis records were returned by the API." />
          ) : (
            <div className={cardClass}>
              <h2 className="font-bold">Recent Form</h2>
              <div className="mt-3">
                <RecentForm form={selectedRecord.recent_form} />
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}

function RecentForm({ form }) {
  const values = Array.isArray(form)
    ? form
    : typeof form === "string"
      ? form.split("")
      : [];

  if (!values.length) {
    return <span className="text-xs text-slate-500">Not available</span>;
  }

  return (
    <div className="flex gap-1">
      {values.slice(-5).map((item, index) => {
        const won =
          String(item).toLowerCase() === "w" ||
          String(item).toLowerCase() === "win" ||
          item === 1 ||
          item === true;

        return (
          <span
            key={index}
            className={`flex h-6 w-6 items-center justify-center rounded-md text-[10px] font-bold ${
              won
                ? "bg-emerald-400/15 text-emerald-300"
                : "bg-red-400/15 text-red-300"
            }`}
          >
            {won ? "W" : "L"}
          </span>
        );
      })}
    </div>
  );
}

function TeamSelectionPage() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadSelection() {
    setLoading(true);
    setError("");
    try {
      const response = await fetch(`${API}/api/team-selection`);
      const json = await response.json();
      if (!response.ok) {
        throw new Error(json.detail || "Unable to load team selection.");
      }
      setData(json);
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadSelection();
  }, []);

  const players = Array.isArray(data?.players) ? data.players : [];
  const roleSummary = data?.role_summary || {};

  return (
    <div>
      <PageHeading
        eyebrow="Squad Intelligence"
        title="Team Selection"
        description="View the optimized playing XI generated from the project's player selection results."
        action={
          <button
            onClick={loadSelection}
            className="flex items-center gap-2 rounded-xl border border-white/10 px-4 py-2.5 text-sm text-slate-300 hover:bg-white/5"
          >
            <RefreshCw size={16} /> Refresh
          </button>
        }
      />

      {loading && <LoadingState message="Loading optimized playing XI..." />}
      {error && <ErrorState message={error} onRetry={loadSelection} />}

      {!loading && !error && data && (
        <>
          <div className="mb-5 grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
            <StatCard
              label="Selected Players"
              value={formatNumber(data.selection_count ?? players.length)}
              detail="Players in the optimized XI"
              icon={Users}
            />
            <StatCard
              label="Selection Type"
              value="Optimized XI"
              detail="Global player selection"
              icon={Trophy}
              color="purple"
            />
            <StatCard
              label="Data Source"
              value={data.source ? "Available" : "—"}
              detail={data.source || "Selection output"}
              icon={Activity}
              color="green"
            />
          </div>

          <div className={`${cardClass} mb-5`}>
            <h2 className="font-bold">
              {data.title || "Optimized Playing XI"}
            </h2>
            <p className="mt-2 text-xs leading-5 text-amber-300/80">
              This is the global optimized playing XI from the available
              selection output. It is not a franchise-specific squad.
            </p>
          </div>

          {Object.keys(roleSummary).length > 0 && (
            <div className="mb-5 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              {Object.entries(roleSummary).map(([role, count]) => (
                <StatCard
                  key={role}
                  label={role}
                  value={formatNumber(count)}
                  detail="Selected players"
                  icon={Users}
                  color="purple"
                />
              ))}
            </div>
          )}

          {players.length > 0 ? (
            <div className={cardClass}>
              <h2 className="mb-4 font-bold">Selected Players</h2>
              <div className="overflow-x-auto">
                <table className="w-full min-w-[700px] text-left text-sm">
                  <thead className="border-b border-white/10 text-xs text-slate-500">
                    <tr>
                      <th className="px-3 py-3">#</th>
                      <th className="px-3 py-3">Player</th>
                      <th className="px-3 py-3">Role</th>
                      <th className="px-3 py-3">Runs</th>
                      <th className="px-3 py-3">Strike Rate</th>
                      <th className="px-3 py-3">Wickets</th>
                      <th className="px-3 py-3">Economy</th>
                    </tr>
                  </thead>
                  <tbody>
                    {players.map((player, index) => (
                      <tr
                        key={player.player || player.name || index}
                        className="border-b border-white/5 last:border-0"
                      >
                        <td className="px-3 py-4 text-slate-500">
                          {index + 1}
                        </td>
                        <td className="px-3 py-4 font-semibold">
                          {player.player || player.name || "—"}
                        </td>
                        <td className="px-3 py-4 text-blue-300">
                          {player.role || "—"}
                        </td>
                        <td className="px-3 py-4">
                          {formatNumber(player.runs)}
                        </td>
                        <td className="px-3 py-4">
                          {player.strike_rate ?? "—"}
                        </td>
                        <td className="px-3 py-4">
                          {formatNumber(player.wickets)}
                        </td>
                        <td className="px-3 py-4">
                          {player.economy ?? "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <EmptyState message="No player records were found in the selection response." />
          )}
        </>
      )}
    </div>
  );
}

function StatisticsPage() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadStatistics() {
    setLoading(true);
    setError("");
    try {
      const response = await fetch(`${API}/api/statistics`);
      const json = await response.json();
      if (!response.ok) {
        throw new Error(json.detail || "Unable to load statistics.");
      }
      setData(json);
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadStatistics();
  }, []);

  const teamWins = data?.team_wins || [];
  const seasonWins = data?.season_wins || [];
  const topPlayers = data?.top_players || [];
  const venueCounts = data?.venue_counts || [];

  return (
    <div>
      <PageHeading
        eyebrow="Historical Insights"
        title="IPL Statistics"
        description="Explore match, team, season, player and venue statistics from the historical dataset."
        action={
          <button
            onClick={loadStatistics}
            className="flex items-center gap-2 rounded-xl border border-white/10 px-4 py-2.5 text-sm text-slate-300 hover:bg-white/5"
          >
            <RefreshCw size={16} /> Refresh
          </button>
        }
      />

      {loading && <LoadingState message="Loading IPL statistics..." />}
      {error && <ErrorState message={error} onRetry={loadStatistics} />}

      {!loading && !error && data && (
        <>
          <div className="mb-6 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <StatCard
              label="Total Matches"
              value={formatNumber(data.total_matches)}
              detail="Historical match records"
              icon={Trophy}
              color="amber"
            />
            <StatCard
              label="Teams"
              value={formatNumber(data.total_teams)}
              detail="Teams in the dataset"
              icon={Users}
            />
            <StatCard
              label="Venues"
              value={formatNumber(data.total_venues)}
              detail="Recorded match venues"
              icon={Activity}
              color="purple"
            />
            <StatCard
              label="Seasons"
              value={formatNumber(data.seasons)}
              detail="Seasons represented"
              icon={CalendarDays}
              color="green"
            />
          </div>

          <div className="grid gap-5 xl:grid-cols-2">
            <div className={cardClass}>
              <h2 className="mb-5 font-bold">Team Wins</h2>
              {teamWins.length ? (
                <HorizontalBars
                  items={teamWins}
                  labelKeys={["team", "name"]}
                  valueKeys={["wins", "count"]}
                />
              ) : (
                <EmptyState message="No team win statistics available." />
              )}
            </div>

            <div className={cardClass}>
              <h2 className="mb-5 font-bold">Season-wise Wins</h2>
              {seasonWins.length ? (
                <HorizontalBars
                  items={seasonWins}
                  labelKeys={["season", "year"]}
                  valueKeys={["wins", "count"]}
                />
              ) : (
                <EmptyState message="No season statistics available." />
              )}
            </div>

            <div className={cardClass}>
              <h2 className="mb-5 font-bold">Top Players</h2>
              {topPlayers.length ? (
                <div className="space-y-3">
                  {topPlayers.slice(0, 10).map((item, index) => (
                    <div
                      key={item.player || item.name || index}
                      className="flex items-center justify-between gap-3 rounded-xl bg-white/[0.03] p-3"
                    >
                      <div className="flex items-center gap-3">
                        <span className="text-xs text-slate-500">
                          #{index + 1}
                        </span>
                        <span className="text-sm font-semibold">
                          {item.player || item.name || "—"}
                        </span>
                      </div>
                      <span className="text-sm font-bold text-amber-300">
                        {formatNumber(item.awards ?? item.count)}
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <EmptyState message="No top-player statistics available." />
              )}
            </div>

            <div className={cardClass}>
              <h2 className="mb-5 font-bold">Venue Statistics</h2>
              {venueCounts.length ? (
                <HorizontalBars
                  items={venueCounts.slice(0, 10)}
                  labelKeys={["venue", "name"]}
                  valueKeys={["matches", "count"]}
                />
              ) : (
                <EmptyState message="No venue statistics available." />
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
}

function HorizontalBars({ items, labelKeys, valueKeys }) {
  const normalized = items.map((item) => ({
    label:
      labelKeys.map((key) => item[key]).find((value) => value !== undefined) ||
      "—",
    value: Number(
      valueKeys.map((key) => item[key]).find((value) => value !== undefined) ||
        0
    ),
  }));

  const maximum = Math.max(...normalized.map((item) => item.value), 1);

  return (
    <div className="space-y-4">
      {normalized.map((item, index) => (
        <div key={`${item.label}-${index}`}>
          <div className="mb-1.5 flex justify-between gap-3 text-xs">
            <span className="max-w-[75%] truncate text-slate-300">
              {item.label}
            </span>
            <span className="font-semibold text-slate-400">
              {formatNumber(item.value)}
            </span>
          </div>
          <div className="h-2.5 overflow-hidden rounded-full bg-white/5">
            <div
              className="h-full rounded-full bg-blue-400"
              style={{
                width: `${Math.max(0, (item.value / maximum) * 100)}%`,
              }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}

function MatchHistoryPage({ availableTeams }) {
  const [data, setData] = useState(null);
  const [team, setTeam] = useState("");
  const [season, setSeason] = useState("");
  const [limit] = useState(20);
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadHistory(nextOffset = offset) {
    setLoading(true);
    setError("");
    try {
      const params = new URLSearchParams({
        limit: String(limit),
        offset: String(nextOffset),
      });
      if (team) params.set("team", team);
      if (season) params.set("season", season);

      const response = await fetch(
        `${API}/api/match-history?${params.toString()}`
      );
      const json = await response.json();
      if (!response.ok) {
        throw new Error(json.detail || "Unable to load match history.");
      }
      setData(json);
      setOffset(nextOffset);
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadHistory(0);
  }, [team, season]);

  const matches = Array.isArray(data)
    ? data
    : data?.matches || data?.records || data?.history || [];

  const total = Number(data?.total ?? data?.total_matches ?? matches.length);

  return (
    <div>
      <PageHeading
        eyebrow="Historical Records"
        title="Match History"
        description="Search and review historical IPL matches, teams, winners, venues and match results."
        action={
          <button
            onClick={() => loadHistory(offset)}
            className="flex items-center gap-2 rounded-xl border border-white/10 px-4 py-2.5 text-sm text-slate-300 hover:bg-white/5"
          >
            <RefreshCw size={16} /> Refresh
          </button>
        }
      />

      <div className={`${cardClass} mb-5`}>
        <div className="grid gap-4 md:grid-cols-2">
          <label className="text-sm">
            <span className="mb-2 block text-slate-400">Filter by team</span>
            <select
              value={team}
              onChange={(event) => setTeam(event.target.value)}
              className={inputClass}
            >
              <option value="">All teams</option>
              {availableTeams.map((item) => (
                <option key={item} value={item}>
                  {item}
                </option>
              ))}
            </select>
          </label>

          <label className="text-sm">
            <span className="mb-2 block text-slate-400">Filter by season</span>
            <input
              type="text"
              placeholder="Example: 2023 or 2023/24"
              value={season}
              onChange={(event) => setSeason(event.target.value)}
              className={inputClass}
            />
          </label>
        </div>
      </div>

      {loading && <LoadingState message="Loading match history..." />}
      {error && <ErrorState message={error} onRetry={() => loadHistory(offset)} />}

      {!loading && !error && (
        <>
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <p className="text-sm text-slate-400">
              Showing {matches.length} match records
              {total ? ` · ${formatNumber(total)} total records` : ""}
            </p>
            <div className="flex gap-2">
              <button
                disabled={offset <= 0}
                onClick={() => loadHistory(Math.max(0, offset - limit))}
                className="rounded-lg border border-white/10 p-2 text-slate-300 hover:bg-white/5 disabled:opacity-30"
                aria-label="Previous page"
              >
                <ChevronLeft size={18} />
              </button>
              <button
                disabled={matches.length < limit}
                onClick={() => loadHistory(offset + limit)}
                className="rounded-lg border border-white/10 p-2 text-slate-300 hover:bg-white/5 disabled:opacity-30"
                aria-label="Next page"
              >
                <ChevronRight size={18} />
              </button>
            </div>
          </div>

          {matches.length ? (
            <div className={cardClass}>
              <div className="overflow-x-auto">
                <table className="w-full min-w-[900px] text-left text-sm">
                  <thead className="border-b border-white/10 text-xs text-slate-500">
                    <tr>
                      <th className="px-3 py-3">Match ID</th>
                      <th className="px-3 py-3">Date</th>
                      <th className="px-3 py-3">Season</th>
                      <th className="px-3 py-3">Team 1</th>
                      <th className="px-3 py-3">Team 2</th>
                      <th className="px-3 py-3">Winner</th>
                      <th className="px-3 py-3">Venue</th>
                      <th className="px-3 py-3">Player of Match</th>
                    </tr>
                  </thead>
                  <tbody>
                    {matches.map((match, index) => (
                      <tr
                        key={match.id ?? index}
                        className="border-b border-white/5 last:border-0"
                      >
                        <td className="px-3 py-4 text-slate-500">
                          {match.id ?? "—"}
                        </td>
                        <td className="px-3 py-4">{match.date || "—"}</td>
                        <td className="px-3 py-4">{match.season || "—"}</td>
                        <td className="px-3 py-4">{match.team1 || "—"}</td>
                        <td className="px-3 py-4">{match.team2 || "—"}</td>
                        <td className="px-3 py-4 font-semibold text-emerald-300">
                          {match.winner || "No result"}
                        </td>
                        <td className="max-w-[180px] truncate px-3 py-4">
                          {match.venue || "—"}
                        </td>
                        <td className="px-3 py-4">
                          {match.player_of_match || "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <EmptyState message="No match records found for these filters." />
          )}
        </>
      )}
    </div>
  );
}

function App() {
  const [activePage, setActivePage] = useState("Overview");

  const [backendOnline, setBackendOnline] = useState(false);
  const [health, setHealth] = useState(null);
  const [availableTeams, setAvailableTeams] = useState([]);
  const [venues, setVenues] = useState([]);

  const [team1, setTeam1] = useState("Chennai Super Kings");
  const [team2, setTeam2] = useState("Royal Challengers Bengaluru");
  const [venue, setVenue] = useState("M Chinnaswamy Stadium");
  const [matchDate, setMatchDate] = useState("2026-12-01");

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    async function loadBackendData() {
      try {
        const [healthResponse, teamsResponse] = await Promise.all([
          fetch(`${API}/api/health`),
          fetch(`${API}/api/teams`),
        ]);

        if (!healthResponse.ok || !teamsResponse.ok) {
          throw new Error("Backend returned an unsuccessful response.");
        }

        const healthData = await healthResponse.json();
        const teamsData = await teamsResponse.json();

        setHealth(healthData);
        setAvailableTeams(teamsData.teams || []);
        setVenues(teamsData.venues || []);
        setBackendOnline(true);

        if (teamsData.teams?.includes("Chennai Super Kings")) {
          setTeam1("Chennai Super Kings");
        }

        if (teamsData.teams?.includes("Royal Challengers Bengaluru")) {
          setTeam2("Royal Challengers Bengaluru");
        }

        if (teamsData.venues?.includes("M Chinnaswamy Stadium")) {
          setVenue("M Chinnaswamy Stadium");
        } else if (teamsData.venues?.length > 0) {
          setVenue(teamsData.venues[0]);
        }
      } catch (err) {
        setBackendOnline(false);
        setError(
          err.message ||
            "Cannot connect to the prediction server. Start FastAPI on port 8000."
        );
      }
    }

    loadBackendData();
  }, []);

  async function handlePrediction(event) {
    event.preventDefault();
    setError("");
    setResult(null);

    if (team1 === team2) {
      setError("Please select two different teams.");
      return;
    }

    setLoading(true);

    try {
      const response = await fetch(`${API}/api/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify({
          team1,
          team2,
          venue,
          match_date: matchDate,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Prediction request failed.");
      }

      setResult(data);
    } catch (err) {
      setError(err.message || "Unable to generate prediction.");
    } finally {
      setLoading(false);
    }
  }

  const pageTitles = {
    Overview: "Dashboard Overview",
    "Match Prediction": "Match Prediction",
    "Team Analysis": "Team Analysis",
    "Team Selection": "Team Selection",
    Statistics: "IPL Statistics",
    "Match History": "Match History",
  };

  const pageContent = useMemo(() => {
    switch (activePage) {
      case "Overview":
        return (
          <OverviewPage
            health={health}
            availableTeams={availableTeams}
            onNavigate={setActivePage}
          />
        );

      case "Match Prediction":
        return (
          <MatchPredictionPage
            backendOnline={backendOnline}
            availableTeams={availableTeams}
            venues={venues}
            team1={team1}
            setTeam1={setTeam1}
            team2={team2}
            setTeam2={setTeam2}
            venue={venue}
            setVenue={setVenue}
            matchDate={matchDate}
            setMatchDate={setMatchDate}
            result={result}
            error={error}
            loading={loading}
            onPredict={handlePrediction}
          />
        );

      case "Team Analysis":
        return <TeamAnalysisPage availableTeams={availableTeams} />;

      case "Team Selection":
        return <TeamSelectionPage />;

      case "Statistics":
        return <StatisticsPage />;

      case "Match History":
        return <MatchHistoryPage availableTeams={availableTeams} />;

      default:
        return (
          <OverviewPage
            health={health}
            availableTeams={availableTeams}
            onNavigate={setActivePage}
          />
        );
    }
  }, [
    activePage,
    health,
    availableTeams,
    backendOnline,
    venues,
    team1,
    team2,
    venue,
    matchDate,
    result,
    error,
    loading,
  ]);

  return (
    <div className="min-h-screen bg-[#080d1a] text-white">
      <Sidebar
        backendOnline={backendOnline}
        activePage={activePage}
        onNavigate={setActivePage}
      />

      <main className="min-h-screen lg:ml-64">
        <header className="sticky top-0 z-10 flex items-center justify-between border-b border-white/10 bg-[#080d1a]/90 px-5 py-4 backdrop-blur-xl md:px-8">
          <div>
            <p className="text-xs text-slate-500">
              IPL ANALYTICS / {activePage.toUpperCase()}
            </p>
            <h2 className="mt-1 text-xl font-bold">
              {pageTitles[activePage] || "Dashboard"}
            </h2>
          </div>

          <div className="flex items-center gap-3">
            <span className="hidden text-xs text-slate-400 sm:block">
              <span
                className={`mr-2 inline-block h-2 w-2 rounded-full ${
                  backendOnline ? "bg-emerald-400" : "bg-red-400"
                }`}
              />
              {backendOnline ? "Backend Online" : "Backend Offline"}
            </span>
            <div className="flex h-10 w-10 items-center justify-center rounded-full border border-blue-400/30 bg-blue-500/15 text-sm font-bold text-blue-300">
              IP
            </div>
          </div>
        </header>

        <div className="space-y-7 p-5 md:p-8">
          {!backendOnline && (
            <div className="rounded-xl border border-red-400/20 bg-red-400/5 p-3 text-sm text-red-300">
              Backend connection unavailable. Make sure FastAPI is running at
              http://127.0.0.1:8000.
            </div>
          )}

          {pageContent}
        </div>
      </main>
    </div>
  );
}

export default App;
