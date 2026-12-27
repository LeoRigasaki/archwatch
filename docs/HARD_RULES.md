# Hard rules

- Discovery is read-only. No model provider credentials or generative calls in development.
- Architecture facts require verified evidence. Diagrams compile from reviewed specifications.
- Never commit secrets, webhook URLs or absolute local paths.
- An external reference sheet may be used for comparison only, named at run time and never committed: never a
  source for published fields or gold labels. Never download or use third-party images.
- Only ArchWatch's own approved diagrams may be used as house-style references, never third-party images.
- One PR per task, CI green before merge, tests for every change.
- Publication requires explicit review. Discovery never changes the release.
- No Co-Authored-By trailers in commits.
