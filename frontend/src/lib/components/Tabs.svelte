<script lang="ts" generics="T extends string">
	interface Props {
		label: string;
		options: { value: T; text: string }[];
		value: T;
		onchange: (value: T) => void;
	}
	let { label, options, value, onchange }: Props = $props();
</script>

<div class="flex flex-wrap gap-1" role="group" aria-label={label}>
	{#each options as option (option.value)}
		<button
			type="button"
			aria-pressed={option.value === value}
			onclick={() => onchange(option.value)}
			class="cursor-pointer rounded-md border px-2.5 py-1 text-xs transition-colors focus-visible:outline-2 focus-visible:outline-[var(--color-null-accent)]
				{option.value === value
				? 'border-[var(--color-null-accent)] text-[var(--color-null-accent)]'
				: 'border-[var(--color-null-border)] text-[var(--color-null-text-dim)] hover:border-[var(--color-null-border-hover)]'}"
		>
			{option.text}
		</button>
	{/each}
</div>
