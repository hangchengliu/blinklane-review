# Security Policy / 安全政策

## Supported Versions

BlinkLane is currently a public preview. Security fixes target the latest commit on `main`.

## Threat Model

- The API is unauthenticated and binds to loopback by convention. Do not run it with `--host 0.0.0.0`.
- `/api/media/source` serves only MP4 paths registered in the local database. `/api/media/{path}` stays inside the data directory.
- Analyze requests accept only plain `*.pt` weight filenames.

## Reporting a Vulnerability

Please do not open public issues for vulnerabilities that expose private video, local paths, or personal data.

If this repository has GitHub private vulnerability reporting enabled, use that. Otherwise, open a minimal issue that says you have a security report without including sensitive details.

## Privacy Expectations

- Do not attach real dashcam footage to public issues.
- Blur license plates, faces, road signs near home/work, and GPS traces before sharing screenshots.
- Prefer synthetic videos or tiny reproducible fixtures.
