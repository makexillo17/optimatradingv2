<script lang="ts">
	import { panel } from '$lib/state/anemona.svelte';
	import StatusOrbit from './StatusOrbit.svelte';

	const ORBIT = {
		connected: ['RUNNING', 'EN VIVO'],
		connecting: ['IDLE', 'CONECTANDO'],
		reconnecting: ['RECONNECTING', 'REINTENTANDO'],
		offline: ['IDLE', 'SIN CONEXIÓN']
	} as const;
	let orbit = $derived(ORBIT[panel.connection]);
</script>

<header
	class="col-span-full flex flex-wrap items-center justify-between gap-4 rounded-[var(--radius-card)] border border-[var(--color-null-border)] bg-[var(--color-null-surface)] px-5 py-4"
>
	<div class="flex items-center gap-4">
		<div class="flex flex-col">
			<h1 class="font-data text-lg font-bold tracking-[0.3em]" aria-label="NULL">𝔑𝔘𝔏𝔏</h1>
			<span class="text-[10px] uppercase tracking-[0.2em] text-[var(--color-null-text-dim)]">
				Anémona · Polymarket
			</span>
		</div>
		<div class="mx-2 h-8 w-px bg-[var(--color-null-border)]"></div>
		<StatusOrbit status={orbit[0]} label={orbit[1]} />
	</div>
	<span
		class="rounded-[var(--radius-button)] border border-[var(--color-null-accent)]/40 px-3 py-1.5 text-xs text-[var(--color-null-accent)]"
	>
		Simulación: sin órdenes reales
	</span>
</header>
