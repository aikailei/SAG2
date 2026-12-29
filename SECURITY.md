# Security

## Reporting a security issue

If you find a security issue, contact the maintainers through a channel other than an issue; do not disclose it publicly.

## Keys and .env

- Never commit `.env` or any key to the repository.
- Keys live only in `.env` or environment variables; `.env` is gitignored.
- Check the diff before committing and make sure no key, endpoint credential or judge API key leaks.
