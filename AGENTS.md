## Kitchen architecture
- Keep simulation rules, synthetic Q-values, votes, and evaluation curves in `interface/src/mock/mockEngine.ts` behind the engine interface so exported Python trajectories can replace the mock without UI rewrites.
- Instantiate the engine per mounted app, never at module scope, to keep random mock data out of SSR global evaluation.
- Render the full-bleed kitchen with custom SVG game assets and use semantic CSS tokens for all illustration colors so the game and controls share one design system.
