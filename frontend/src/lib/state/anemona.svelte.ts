import {
	API_BASE,
	ApiError,
	get,
	type Alert,
	type Entity,
	type EntityStatus,
	type Overview,
	type Readiness,
	type Severity,
	type WalkForward
} from '$lib/api';

export type Connection = 'connecting' | 'connected' | 'reconnecting' | 'offline';

const REFRESH_MS = 60_000;
const PING_MS = 25_000;
const MAX_ALERTS = 100;
const MAX_DELAY_MS = 30_000;

class Panel {
	connection = $state<Connection>('offline');
	readiness = $state<Readiness | null>(null);
	overview = $state<Overview | null>(null);
	alerts = $state<Alert[]>([]);
	entities = $state<Entity[]>([]);
	walkForward = $state<WalkForward | null>(null);
	severity = $state<Severity | 'all'>('all');
	status = $state<EntityStatus>('active');
	loaded = $state(false);
	error = $state<string | null>(null);

	#socket: WebSocket | null = null;
	#attempt = 0;
	#retry: ReturnType<typeof setTimeout> | undefined;
	#ping: ReturnType<typeof setInterval> | undefined;
	#refresh: ReturnType<typeof setInterval> | undefined;
	#stopped = true;

	visibleAlerts = $derived(
		this.severity === 'all' ? this.alerts : this.alerts.filter((a) => a.severity === this.severity)
	);

	start(): () => void {
		this.#stopped = false;
		void this.refresh();
		this.#refresh = setInterval(() => void this.refresh(), REFRESH_MS);
		this.#connect();
		return () => this.#stop();
	}

	async refresh(): Promise<void> {
		// Cada bloque se carga por separado: el fallo de uno no vacía los demás.
		const results = await Promise.allSettled([
			get<Readiness>('/ready', [503]).then((r) => (this.readiness = r)),
			get<Overview>('/stats/overview').then((r) => (this.overview = r)),
			get<Alert[]>(`/alerts/feed?limit=${MAX_ALERTS}`).then((r) => this.#merge(r)),
			this.loadEntities(),
			this.#loadWalkForward()
		]);
		const failed = results.find((r) => r.status === 'rejected');
		this.error = failed ? (failed.reason as Error).message : null;
		this.loaded = true;
	}

	async loadEntities(): Promise<void> {
		const wanted = this.status;
		const found = await get<Entity[]>(`/entities?status=${wanted}&venue=polymarket&limit=50`);
		if (wanted === this.status) this.entities = found; // descarta respuestas de un filtro anterior
	}

	async setStatus(status: EntityStatus): Promise<void> {
		this.status = status;
		this.entities = [];
		try {
			await this.loadEntities();
		} catch (error) {
			this.error = (error as Error).message;
		}
	}

	async #loadWalkForward(): Promise<void> {
		try {
			this.walkForward = await get<WalkForward>('/stats/walk-forward');
		} catch (error) {
			if (!(error instanceof ApiError && error.status === 404)) throw error;
			this.walkForward = null; // aún no se ha guardado ninguno
		}
	}

	#merge(incoming: Alert[]): void {
		const byId = new Map([...this.alerts, ...incoming].map((a) => [a.alert_id, a]));
		this.alerts = [...byId.values()]
			.sort((a, b) => b.detected_at.localeCompare(a.detected_at))
			.slice(0, MAX_ALERTS);
	}

	#connect(): void {
		if (this.#stopped) return;
		this.connection = this.#attempt ? 'reconnecting' : 'connecting';
		const socket = new WebSocket(`${API_BASE.replace(/^http/, 'ws')}/ws/alerts`);
		this.#socket = socket;
		socket.onopen = () => {
			this.#ping = setInterval(() => socket.send('ping'), PING_MS);
		};
		socket.onmessage = (event) => {
			const message = JSON.parse(event.data as string) as { type: string; data?: Alert };
			if (message.type === 'ready') {
				if (this.#attempt) void this.refresh(); // recupera lo emitido durante el corte
				this.#attempt = 0;
				this.connection = 'connected';
			} else if (message.type === 'alert' && message.data) {
				this.#merge([message.data]);
			}
		};
		socket.onclose = () => {
			clearInterval(this.#ping);
			if (this.#stopped) return;
			this.connection = 'reconnecting';
			const delay = Math.min(1000 * 2 ** this.#attempt, MAX_DELAY_MS);
			this.#attempt += 1;
			this.#retry = setTimeout(() => this.#connect(), delay * (0.5 + Math.random() / 2));
		};
	}

	#stop(): void {
		this.#stopped = true;
		clearInterval(this.#refresh);
		clearInterval(this.#ping);
		clearTimeout(this.#retry);
		this.#socket?.close(1000);
		this.#socket = null;
		this.connection = 'offline';
	}
}

export const panel = new Panel();
