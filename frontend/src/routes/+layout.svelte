<script lang="ts">
	import './layout.css';
	import { onMount } from 'svelte';
	import Header from '$lib/components/Header.svelte';
	import { panel } from '$lib/state/anemona.svelte';

	let { children } = $props();

	onMount(() => panel.start());
</script>

<svelte:head>
	<title>NULL · Anémona</title>
</svelte:head>

<div class="flex min-h-dvh flex-col bg-[var(--color-null-black)]">
	<main class="bento-grid flex-1 content-start">
		<Header />
		{#if panel.error}
			<p
				role="alert"
				class="col-span-full rounded-[var(--radius-button)] border border-[var(--color-null-veto)]/50 px-4 py-2.5 text-sm text-[var(--color-null-veto)]"
			>
				{panel.error}. Se reintentará en un minuto.
			</p>
		{/if}
		{@render children()}
	</main>
</div>
