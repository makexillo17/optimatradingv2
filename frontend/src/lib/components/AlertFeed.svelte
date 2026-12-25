<script lang="ts">
	import type { Alert, Severity } from '$lib/api';
	import { ACTION_LABEL, BLOCK_LABEL, fixed, money, safeUrl, when } from '$lib/format';
	import { panel } from '$lib/state/anemona.svelte';
	import BentoCard from './BentoCard.svelte';
	import Tabs from './Tabs.svelte';

	const FILTERS: { value: Severity | 'all'; text: string }[] = [
		{ value: 'all', text: 'Todas' },
		{ value: 'notify', text: 'Avisadas' },
		{ value: 'log', text: 'Solo registro' }
	];

	function environment(alert: Alert): string {
		const reasons = alert.optima_context.blocking_reasons ?? [];
		if (!reasons.length) return 'Entorno favorable';
		return `Bloqueada: ${reasons.map((r) => BLOCK_LABEL[r] ?? r).join(', ')}`;
	}

	/** Sin libro vigente la API envía ceros en ambos campos. */
	const hasBook = (a: Alert) => (a.optima_context.order_flow?.spread_bps ?? 0) > 0;

	const RISK: Record<string, string> = { normal: 'Normal', reduced: 'Reducido', paused: 'En pausa' };
	const CONVICTION: Record<string, string> = {
		single: 'una cuenta',
		high: 'varias cuentas',
		blocked: 'entrada bloqueada',
		paused: 'grupo en pausa',
		exit: 'salida'
	};
	const AI_REASON: Record<string, string> = {
		not_configured: 'sin configurar',
		exit_event: 'no se audita una salida'
	};

	function risk(alert: Alert): string {
		const { state = '', conviction = '' } = alert.risk_decision;
		return `${RISK[state] ?? '—'} · ${CONVICTION[conviction] ?? '—'}`;
	}

	function verdict(alert: Alert): string {
		const ai = alert.ai_audit;
		if (!ai.classification) return `No disponible${ai.reason ? ` (${AI_REASON[ai.reason] ?? ai.reason})` : ''}`;
		return `${ai.classification} · confianza ${fixed(ai.confidence_score)}`;
	}
</script>

<BentoCard title="Alertas">
	{#snippet headerRight()}
		<Tabs
			label="Filtrar alertas"
			options={FILTERS}
			value={panel.severity}
			onchange={(v) => (panel.severity = v)}
		/>
	{/snippet}
	<ul class="max-h-[34rem] space-y-2 overflow-y-auto pr-1">
		{#each panel.visibleAlerts as alert (alert.alert_id)}
			<li class="rounded-md bg-[var(--color-null-black)]">
				<details class="group">
					<summary
						class="flex cursor-pointer list-none items-start justify-between gap-3 px-3 py-2.5 focus-visible:outline-2 focus-visible:outline-[var(--color-null-accent)]"
					>
						<div class="min-w-0">
							<p class="text-sm">
								<span class="font-semibold text-[var(--color-null-accent)]">
									{ACTION_LABEL[alert.action]}
									{alert.market?.outcome ?? alert.direction}
								</span>
								<span class="break-words">
									{alert.market?.question ?? 'Mercado sin identificar'}
								</span>
							</p>
							<p class="mt-0.5 text-xs text-[var(--color-null-text-dim)]">{environment(alert)}</p>
						</div>
						<div class="font-data shrink-0 text-right text-xs">
							<p>{money(alert.notional_usd)} a {fixed(alert.trigger_price, 3)}</p>
							<p class="text-[var(--color-null-text-dim)]">{when(alert.detected_at)}</p>
						</div>
					</summary>
					<dl
						class="grid grid-cols-1 gap-x-6 gap-y-1.5 border-t border-[var(--color-null-border)] px-3 py-3 text-xs sm:grid-cols-2"
					>
						{#each [['Auditor de IA', verdict(alert)], ['Riesgo', risk(alert)], ['Nocional simulado', money(alert.risk_decision.authorized_usd)], ['Diferencial', hasBook(alert) ? `${fixed(alert.optima_context.order_flow?.spread_bps, 0)} pb` : 'Sin libro'], ['Profundidad', hasBook(alert) ? money(alert.optima_context.order_flow?.orderbook_depth_usd_1pct) : 'Sin libro'], ['Movimiento en 1 h', `${fixed(alert.optima_context.already_moved_pct_1h, 1)} puntos`]] as [name, value] (name)}
							<div class="flex justify-between gap-3">
								<dt class="text-[var(--color-null-text-dim)]">{name}</dt>
								<dd class="text-right">{value}</dd>
							</div>
						{/each}
						{#if alert.ai_audit.catalyst_summary}
							<p class="sm:col-span-2">{alert.ai_audit.catalyst_summary}</p>
						{/if}
						{#if safeUrl(alert.market?.url)}
							<a
								href={safeUrl(alert.market?.url)}
								target="_blank"
								rel="noopener noreferrer"
								class="text-[var(--color-null-accent)] underline sm:col-span-2">Ver el mercado</a
							>
						{/if}
					</dl>
				</details>
			</li>
		{:else}
			<li class="py-10 text-center text-sm text-[var(--color-null-text-dim)]">
				{panel.loaded ? 'No hay alertas con este filtro.' : 'Cargando…'}
			</li>
		{/each}
	</ul>
</BentoCard>
