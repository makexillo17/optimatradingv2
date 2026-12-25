<script lang="ts">
	import { get, type EntityStatus, type Episode, type Score } from '$lib/api';
	import { fixed, money, percent, safeUrl, shortAddress, STATUS_LABEL, when } from '$lib/format';
	import { panel } from '$lib/state/anemona.svelte';
	import BentoCard from './BentoCard.svelte';
	import Tabs from './Tabs.svelte';

	const STATUSES = (['active', 'probation', 'candidate', 'decayed'] as EntityStatus[]).map(
		(value) => ({ value, text: STATUS_LABEL[value] })
	);

	let selected = $state<string | null>(null);
	let detail = $state<{ episodes: Episode[]; scores: Score[] } | null>(null);
	let failure = $state<string | null>(null);

	async function open(id: string) {
		selected = selected === id ? null : id;
		detail = null;
		failure = null;
		if (!selected) return;
		try {
			const [episodes, scores] = await Promise.all([
				get<Episode[]>(`/entities/${id}/episodes?limit=50`),
				get<Score[]>(`/entities/${id}/scores?limit=10`)
			]);
			if (selected === id) detail = { episodes, scores: scores.reverse() };
		} catch (error) {
			if (selected === id) failure = (error as Error).message;
		}
	}

	function choose(status: EntityStatus) {
		selected = null;
		void panel.setStatus(status);
	}
</script>

<BentoCard title="Cuentas vigiladas">
	{#snippet headerRight()}
		<Tabs label="Filtrar cuentas" options={STATUSES} value={panel.status} onchange={choose} />
	{/snippet}
	<div class="overflow-x-auto">
		<table class="w-full min-w-[40rem] text-left text-xs">
			<thead class="text-[var(--color-null-text-dim)]">
				<tr class="[&>th]:px-2 [&>th]:py-2 [&>th]:font-medium">
					<th>Cuenta</th>
					<th class="text-right">Score</th>
					<th class="text-right">Wilson</th>
					<th class="text-right">Profit factor</th>
					<th class="text-right">Episodios</th>
					<th class="text-right">Fuera de muestra</th>
					<th class="text-right">Última actividad</th>
				</tr>
			</thead>
			<tbody class="font-data">
				{#each panel.entities as entity (entity.entity_id)}
					<tr
						class="border-t border-[var(--color-null-border)] hover:bg-[var(--color-null-surface-hover)] [&>td]:px-2 [&>td]:py-2"
					>
						<td>
							<button
								type="button"
								class="cursor-pointer text-[var(--color-null-accent)] underline-offset-2 hover:underline focus-visible:outline-2"
								aria-expanded={selected === entity.entity_id}
								title={entity.address}
								onclick={() => open(entity.entity_id)}>{shortAddress(entity.address)}</button
							>
						</td>
						<td class="text-right">{fixed(entity.latest_score?.composite_score, 3)}</td>
						<td class="text-right">{fixed(entity.latest_score?.wilson_lb)}</td>
						<td class="text-right">{fixed(entity.latest_score?.profit_factor)}</td>
						<td class="text-right">{entity.latest_score?.episodes_n ?? '—'}</td>
						<td class="text-right">{entity.latest_score?.oos_episodes_n ?? '—'}</td>
						<td class="text-right">{when(entity.last_activity_at)}</td>
					</tr>
					{#if selected === entity.entity_id}
						<tr>
							<td colspan="7" class="bg-[var(--color-null-black)] p-3">
								{#if failure}
									<p class="text-[var(--color-null-veto)]">{failure}</p>
								{:else if !detail}
									<p class="text-[var(--color-null-text-dim)]">Cargando…</p>
								{:else}
									<h4 class="mb-1 text-[var(--color-null-text-dim)]">Evolución del score</h4>
									<ul class="mb-4 flex flex-wrap gap-x-5 gap-y-1">
										{#each detail.scores as score (score.computed_at)}
											<li>{when(score.computed_at)}: {fixed(score.composite_score, 3)}</li>
										{:else}
											<li>Sin cálculos.</li>
										{/each}
									</ul>
									<h4 class="mb-1 text-[var(--color-null-text-dim)]">Últimos episodios</h4>
									<div class="max-h-72 overflow-y-auto">
										<table class="w-full">
											<thead class="text-[var(--color-null-text-dim)]">
												<tr class="[&>th]:py-1 [&>th]:pr-3 [&>th]:font-normal">
													<th>Mercado</th>
													<th>Apertura</th>
													<th class="text-right">Nocional</th>
													<th class="text-right">Resultado</th>
													<th class="text-right">A 24 h</th>
												</tr>
											</thead>
											<tbody>
												{#each detail.episodes as e (e.episode_id)}
													<tr class="border-t border-[var(--color-null-border)] [&>td]:py-1.5 [&>td]:pr-3">
														<td class="max-w-[18rem] font-sans">
															{#if safeUrl(e.market?.url)}
																<a class="hover:underline" href={safeUrl(e.market?.url)} target="_blank" rel="noopener noreferrer"
																	>{e.market?.question}</a
																>
															{:else}
																Mercado sin identificar
															{/if}
															· {e.market?.outcome ?? e.direction}
															{#if e.is_out_of_sample}
																<span class="text-[var(--color-null-accent)]">· fuera de muestra</span>
															{/if}
														</td>
														<td>{when(e.opened_at)}</td>
														<td class="text-right">{money(e.notional_usd)}</td>
														<td
															class="text-right {(e.realized_pnl_usd ?? 0) < 0
																? 'text-[var(--color-null-veto)]'
																: ''}">{e.closed_at ? money(e.realized_pnl_usd) : 'Abierto'}</td
														>
														<td class="text-right">{percent(e.markout_24h)}</td>
													</tr>
												{:else}
													<tr><td colspan="5">Sin episodios.</td></tr>
												{/each}
											</tbody>
										</table>
									</div>
								{/if}
							</td>
						</tr>
					{/if}
				{:else}
					<tr>
						<td colspan="7" class="py-10 text-center font-sans text-sm text-[var(--color-null-text-dim)]">
							{panel.loaded ? 'No hay cuentas en este estado.' : 'Cargando…'}
						</td>
					</tr>
				{/each}
			</tbody>
		</table>
	</div>
</BentoCard>
