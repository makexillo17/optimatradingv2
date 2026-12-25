<script lang="ts">
	import AlertFeed from '$lib/components/AlertFeed.svelte';
	import EntityTable from '$lib/components/EntityTable.svelte';
	import SystemCard from '$lib/components/SystemCard.svelte';
	import WalkForwardCard from '$lib/components/WalkForwardCard.svelte';
</script>

<div class="lg:col-span-3"><AlertFeed /></div>
<div><SystemCard /></div>
<div class="col-span-full min-w-0"><EntityTable /></div>
<div class="col-span-full min-w-0"><WalkForwardCard /></div>
