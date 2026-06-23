# provi

Small Go library for connecting to local or remote LLM providers.

The shared provider interface is intentionally narrow: send prompts and check
connectivity. Provider-specific features stay on concrete clients. The current
implementation supports Ollama, including local model listing and pulling.

## Usage

```go
package main

import (
	"context"
	"fmt"
	"log"

	"provi"
)

func main() {
	ctx := context.Background()

	client, err := provi.NewOllamaClient()
	if err != nil {
		log.Fatal(err)
	}

	if err := client.CheckConnection(ctx); err != nil {
		log.Fatal(err)
	}

	models, err := client.ListModels(ctx)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(models)

	resp, err := client.SendPrompt(ctx, provi.PromptRequest{
		Model:  "llama3.2",
		Prompt: "Write a one sentence project summary.",
		Options: map[string]any{
			"temperature": 0.7,
		},
	})
	if err != nil {
		log.Fatal(err)
	}

	fmt.Println(resp.Text)
}
```

## Pull a model

```go
err := client.PullModel(ctx, "llama3.2", func(progress provi.OllamaPullProgress) {
	fmt.Println(progress.Status)
})
```
