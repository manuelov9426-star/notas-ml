import { defineCollection, z } from 'astro:content';
import { docsLoader } from '@astrojs/starlight/loaders';
import { docsSchema } from '@astrojs/starlight/schema';

export const collections = {
	docs: defineCollection({
		loader: docsLoader(),
		schema: docsSchema({
			extend: z.object({
				// apertura de capítulo editorial
				kicker: z.string().optional(),
				chapterMeta: z.string().optional(),
			}),
		}),
	}),
};
