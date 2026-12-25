<script lang="ts">
	import { fixed, percent, when } from '$lib/format';
	import { panel } from '$lib/state/anemona.svelte';
	import BentoCard from './BentoCard.svelte';

	let report = $derived(panel.walkForward?.report);
	let rows = $derived.by(() => {
		if (!report) return [];
		const at = `@${report.primary_latency_s}s`;
		return [
			['Teórica, sin costos', 'A'],
			['Copia ciega', `B${at}`],
			['Con filtro de contexto', `C${at}`],
			['Con contexto y riesgo', `D${at}`],
			['Control: cuentas no elegidas', `control_B${at}`]
		].map(([name, key]) => ({ name, s: report.strategies[key] ?? null }));
	});
</script>

<BentoCard title="Validación fuera de muestra">
	{#if report}
		<p class="mb-3 text-sm">{report.verdict}</p>
		<div class="overflow-x-auto">
			<table class="w-full min-w-[34rem] text-left text-xs">
				<thead class="text-[var(--color-null-text-dim)]">
					<tr class="[&>th]:px-2 [&>th]:py-2 [&>th]:font-medium">
						<th>Estrategia</th>
						<th class="text-right">Operaciones</th>
						<th class="text-right">Sharpe</th>
						<th class="text-right">Caída máx.</th>
						<th class="text-right">Profit factor</th>
						<th class="text-right">Por operación</th>
						<th class="text-right">IC 95 %</th>
					</tr>
				</thead>
				<tbody class="font-data">
					{#each rows as row (row.name)}
						<tr class="border-t border-[var(--color-null-border)] [&>td]:px-2 [&>td]:py-2">
							<td class="font-sans">{row.name}</td>
							<td class="text-right">{row.s?.trades ?? 0}</td>
							<td class="text-right">{fixed(row.s?.sharpe)}</td>
							<td class="text-right">{row.s ? `${fixed(row.s.max_drawdown * 100, 1)} %` : '—'}</td>
							<td class="text-right">{fixed(row.s?.profit_factor)}</td>
							<td class="text-right">{percent(row.s?.expectancy)}</td>
							<td class="text-right whitespace-nowrap">
								{row.s?.expectancy_ci95
									? `${percent(row.s.expectancy_ci95[0])} a ${percent(row.s.expectancy_ci95[1])}`
									: '—'}
							</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
		<p class="mt-3 text-xs text-[var(--color-null-text-dim)]">
			{report.primary_latency_s} s de latencia, comisiones e impacto incluidos.
			{report.signals_with_tape} de {report.signals} señales con datos completos. Datos hasta {when(
				report.as_of
			)}.
		</p>
	{:else}
		<p class="py-6 text-sm text-[var(--color-null-text-dim)]">
			{panel.loaded ? 'Todavía no se ha guardado ninguna validación.' : 'Cargando…'}
		</p>
	{/if}
</BentoCard>
