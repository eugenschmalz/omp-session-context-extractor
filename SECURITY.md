# Security policy

Report suspected vulnerabilities privately to the repository maintainers using GitHub's private vulnerability reporting, if available. Do not post session contents or secrets in a public issue. Include a minimal synthetic reproduction and affected version.

The extractor reads local sessions only; it does not transmit them. Visible text and summaries can contain sensitive data or malicious instructions. Output is not a sanitization guarantee. Grant access only to authorized sessions and review results before disclosure. Symlinked session files are not followed; concurrent writes and incomplete trailing records have documented warning/error behavior.
