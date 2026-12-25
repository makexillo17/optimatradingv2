/** Contratos de optima-api (src/api/anemona.py) y cliente de solo lectura. */

const DEFAULT_BASE = 'https://optimatrading-optima-app.af5gdr.easypanel.host';
export const API_BASE = (import.meta.env.VITE_API_BASE || DEFAULT_BASE).replace(/\/+$/, '');

export type EntityStatus = 'candidate' | 'probation' | 'active' | 'decayed' | 'ignored';
export type Severity = 'log' | 'notify';

export interface Score {
	computed_at: string;
	window_days: number;
	episodes_n: number;
	oos_episodes_n: number;
	win_rate_raw: number;
	wilson_lb: number;
	profit_factor: number;
	timing_zscore: number;
	top_trade_share: number;
	human_cadence_score: number;
	composite_score: number;
}

export interface Entity {
	entity_id: string;
	venue: string;
	address: string;
	status: EntityStatus;
	promoted_at: string | null;
	last_activity_at: string;
	latest_score: Score | null;
}

export interface MarketRef {
	question: string;
	outcome: string | null;
	url: string;
}

export interface Episode {
	episode_id: string;
	market_symbol: string;
	market: MarketRef | null;
	direction: string;
	opened_at: string;
	closed_at: string | null;
	avg_entry_price: number;
	avg_exit_price: number | null;
	notional_usd: number;
	realized_pnl_usd: number | null;
	markout_1h: number | null;
	markout_6h: number | null;
	markout_24h: number | null;
	markout_7d: number | null;
	is_out_of_sample: boolean;
}

export interface Alert {
	alert_id: string;
	entity_id: string;
	detected_at: string;
	action: 'open' | 'add' | 'trim' | 'close';
	market_symbol: string;
	market: MarketRef | null;
	direction: string;
	notional_usd: number;
	trigger_price: number;
	severity: Severity;
	delivered: boolean;
	optima_context: {
		environment_allows_entry?: boolean;
		blocking_reasons?: string[];
		already_moved_pct_1h?: number;
		regime?: { regime_type?: string; hurst_exponent?: number };
		order_flow?: { spread_bps?: number; orderbook_depth_usd_1pct?: number };
		event?: { detection_latency_ms?: number; is_out_of_sample?: boolean };
	};
	ai_audit: {
		status?: string;
		reason?: string;
		classification?: string;
		confidence_score?: number;
		catalyst_summary?: string;
	};
	risk_decision: {
		state?: string;
		conviction?: string;
		authorized_usd?: number;
		drawdown?: number;
	};
}

export interface StrategySummary {
	trades: number;
	events: number;
	sharpe: number;
	sortino: number;
	max_drawdown: number;
	profit_factor: number;
	expectancy: number;
	expectancy_ci95: [number, number] | null;
}

export interface WalkForward {
	generated_at: string;
	report: {
		as_of: string;
		verdict: string;
		primary_latency_s: number;
		signals: number;
		signals_with_tape: number;
		strategies: Record<string, StrategySummary | null>;
		context_filter: { blocked_share: number; avoided_losers_share: number | null };
	};
}

export type ServiceState = 'ok' | 'stale' | 'unknown';

export interface Readiness {
	status: 'ready' | 'degraded' | 'not_ready';
	database: 'ok' | 'error' | 'not_configured';
	services: Record<string, ServiceState>;
}

export interface Overview {
	entities: Partial<Record<EntityStatus, number>>;
	alerts_24h: Partial<Record<Severity, number>>;
}

export class ApiError extends Error {
	constructor(
		readonly status: number,
		message: string
	) {
		super(message);
	}
}

export async function get<T>(path: string, accept: number[] = []): Promise<T> {
	let response: Response;
	try {
		response = await fetch(`${API_BASE}/api/v1${path}`, { signal: AbortSignal.timeout(15000) });
	} catch {
		throw new ApiError(0, 'No hay conexión con el servidor');
	}
	if (!response.ok && !accept.includes(response.status)) {
		throw new ApiError(response.status, `El servidor respondió ${response.status}`);
	}
	return (await response.json()) as T;
}
