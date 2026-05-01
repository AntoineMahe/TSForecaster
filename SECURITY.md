# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability within TSForecaster, please send an email to the maintainers. All security vulnerabilities will be promptly addressed.

**Please do not open public issues for security vulnerabilities.**

When reporting a vulnerability, please include:
- Description of the vulnerability
- Steps to reproduce
- Potential impact
- Suggested fix (if any)

We will acknowledge your email within as soon as possible.

## Security Best Practices for Contributors

### Credentials and Secrets

**NEVER commit sensitive information to the repository:**
- Database passwords
- API keys or tokens
- Private keys or certificates
- Authentication credentials
- Personal access tokens

### Environment Variables

All sensitive configuration must use environment variables:

1. **Add to `.env.example`** with placeholder values:
   ```bash
   DATABASE_PASSWORD=your_password_here
   API_KEY=your_api_key_here
   ```

2. **Document in README** how to configure the variable

3. **Use in code** via environment variable access (handled by timeseriesdb package)

### Pre-Commit Hooks

This project recommends using `detect-secrets` to prevent accidental commits of sensitive data.

**Installation:**
```bash
pip install detect-secrets
```

**Setup for this repository:**
```bash
# Initialize baseline
detect-secrets scan > .secrets.baseline

# Add pre-commit hook
cat > .git/hooks/pre-commit << 'EOF'
#!/bin/bash
detect-secrets scan --baseline .secrets.baseline
EOF

chmod +x .git/hooks/pre-commit
```

### Docker Security

1. **Avoid hardcoded paths** containing usernames or personal information in `docker-compose.yaml`
2. **Use environment variables** for all configurable paths
3. **Read-only mounts** for data directories: `:ro`
4. **Principle of least privilege** - containers should only have necessary permissions

### Code Review Checklist

Before submitting a pull request, verify:

- [ ] No `.env` files committed (only `.env.example`)
- [ ] No hardcoded credentials in code
- [ ] No API keys or tokens in configuration files
- [ ] No personal paths or usernames in docker-compose.yaml
- [ ] All secrets use environment variables
- [ ] `.gitignore` updated for new sensitive file types
- [ ] `detect-secrets` scan passes

### Dependency Security

- Regularly update dependencies to patch security vulnerabilities
- Review dependency changes in pull requests
- Use `pip-audit` or `safety` to scan for known vulnerabilities:
  ```bash
  pip install pip-audit
  pip-audit
  ```

## Known Security Considerations

### Database Access

- Database credentials managed via timeseriesdb package
- Credentials stored in `.env` (gitignored)
- PostgreSQL connection uses password authentication
- Recommend using read-only database users for inference

### Docker Network

- Services communicate via Docker network `timeseriesdb_network`
- External network shared with timeseriesdb project
- Grafana default credentials should be changed in production (via `.env`)

### GPU Access

- Training container has GPU access for CUDA/cuDNN
- GPU device IDs configurable in docker-compose.yaml
- No security implications for local development

## Security Updates

We recommend:
- Reviewing CHANGELOG for security-related updates
- Updating Docker base images periodically

## Acknowledgments

We thank the security research community for helping keep TSForecaster and its users safe.

## Contact

For security-related questions or concerns:
- Email: antoine.mahe.89@proton.me
- GitHub: Open an issue (for non-sensitive topics only)

---

Last updated: 2025-12-13
