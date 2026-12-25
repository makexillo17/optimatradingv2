const usd = new Intl.NumberFormat('es-MX', {
	style: 'currency',
	currency: 'USD',
	maximumFractionDigits: 0
});
const moment = new Intl.DateTimeFormat('es-MX', {
	day: '2-digit',
	month: 'short',
	hour: '2-digit',
	minute: '2-digit',
	hour12: false
});

export const NONE = '—';

export const money = (v: number | null | undefined) => (v == null ? NONE : usd.format(v));
export const fixed = (v: number | null | undefined, digits = 2) =>
	v == null ? NONE : v.toFixed(digits);
export const percent = (v: number | null | undefined, digits = 1) =>
	v == null ? NONE : `${v > 0 ? '+' : ''}${(v * 100).toFixed(digits)} %`;
export const when = (v: string | null | undefined) => (v ? moment.format(new Date(v)) : NONE);
export const shortAddress = (v: string) => (v.length > 12 ? `${v.slice(0, 6)}…${v.slice(-4)}` : v);
/** Solo se enlaza a direcciones https: el dato viene de la API. */
export const safeUrl = (v: string | undefined) => (v?.startsWith('https://') ? v : undefined);

export const STATUS_LABEL: Record<string, string> = {
	active: 'Activas',
	probation: 'En cuarentena',
	candidate: 'Candidatas',
	decayed: 'Degradadas',
	ignored: 'Ignoradas'
};
export const ACTION_LABEL: Record<string, string> = {
	open: 'Abre',
	add: 'Amplía',
	trim: 'Reduce',
	close: 'Cierra'
};
export const BLOCK_LABEL: Record<string, string> = {
	OVEREXTENDED_KALMAN: 'el precio ya se movió',
	LOW_LIQUIDITY: 'poca liquidez',
	HIGH_SPREAD: 'diferencial alto',
	RANDOM_WALK_NOISE: 'sin régimen claro',
	ADVERSE_CVD_DIVERGENCE: 'flujo en contra'
};
