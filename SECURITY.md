# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 2.1.x | Yes |
| 2.0.x and older | No |

## What to know before you use the chat

`smile-msi chat` and the MCP server let a model run Python on your machine.

* The model writes the code for `run_script` and for user-made tools.
* That code runs with your user permissions. It can read and write your files.
* By default, the chat does not ask before each script.
* Creating, editing or deleting a user tool always asks first.
* Approval is a review step. It is not a sandbox.

To review every script, use one of these:

* Start the chat with `smile-msi chat --approve-scripts`.
* Tick *Ask before every script the model runs* in **Settings**.

If you use a model you do not trust, or data you do not trust, turn on script approval. Run the
chat in a separate user account or a virtual machine if you need isolation.

## How the chat server protects itself

* The server binds to `127.0.0.1` only. Other computers cannot reach it.
* The server checks the `Host` and `Origin` headers. This blocks DNS-rebinding pages.
* Every API call needs a random token. The server creates a new token at each launch and puts it
  in the URL it opens. Another web page cannot guess it.
* The server serves only PNG, JPG and CSV files from the SMILE MSI data folder, as inert content.
* The API key that you type in **Settings** stays in the memory of the chat process. The chat does
  not write it to the log or to disk. The `ANTHROPIC_API_KEY` variable and `ant auth login` are
  read by the Anthropic SDK in the usual way.
* Changing the provider or the local server URL clears the saved API key from memory.

The MCP server (`python -m smile_msi.mcpserver`) uses standard input and output. It does not open
a network port. It never writes to your saved sessions. Its `run_script` tool has the same
permissions as the chat's `run_script`.

## Report a vulnerability

Use GitHub private vulnerability reporting.

1. Open the repository on GitHub.
2. Click **Security**, then **Report a vulnerability**.
3. Describe the problem, the version, and the steps to reproduce it.

Do not open a public issue for a vulnerability. We aim to answer within seven days.
