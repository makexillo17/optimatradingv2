<script lang="ts">
	import { panel } from '$lib/state/anemona.svelte';
	import BentoCard from './BentoCard.svelte';

	const DATABASE = { ok: 'Conectada', error: 'Sin respuesta', not_configured: 'Sin configurar' };
	const SERVICE = { ok: 'Funcionando', stale: 'Sin señal', unknown: 'Sin datos' };
	const NAMES: Record<string, string> = { 'anemona-worker': 'Vigilancia', 'anemona-cron': 'Cálculo de scores' };

	let rows = $derived.by(() => {
		const r = panel.readiness;
		if (!r) return [];
		return [
			{ name: 'Base de datos', text: DATABASE[r.database], bad: r.database !== 'ok' },
			...Object.entries(r.services).map(([key, state]) => ({
				name: NAMES[key] ?? key,
				text: SERVICE[state],
				bad: state === 'stale'
			}))
		];
	});
	let counts = $derived(panel.overview);
</script>

<BentoCard title="Sistema" variant={rows.some((r) => r.bad) ? 'veto' : 'default'}>
	<dl class="space-y-2 text-sm">
		{#each rows as row (row.name)}
			<div class="flex justify-between gap-3">
				<dt class="text-[var(--color-null-text-dim)]">{row.name}</dt>
				<dd class={row.bad ? 'text-[var(--color-null-veto)]' : ''}>{row.text}</dd>
			</div>
		{:else}
			<p class="text-[var(--color-null-text-dim)]">
				{panel.loaded ? 'No se pudo leer el estado.' : 'Cargando…'}
			</p>
		{/each}
		{#if counts}
			<div class="flex justify-between gap-3 border-t border-[var(--color-null-border)] pt-2">
				<dt class="text-[var(--color-null-text-dim)]">Alertas en 24 h</dt>
				<dd class="font-data">
					{(counts.alerts_24h.notify ?? 0) + (counts.alerts_24h.log ?? 0)}
				</dd>
			</div>
			<div class="flex justify-between gap-3">
				<dt class="text-[var(--color-null-text-dim)]">Avisadas</dt>
				<dd class="font-data">{counts.alerts_24h.notify ?? 0}</dd>
			</div>
		{/if}
	</dl>
</BentoCard>
