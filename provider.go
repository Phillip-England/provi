package provi

import "context"

// Provider is the small cross-provider surface for LLM backends.
//
// Provider-specific capabilities, such as local model downloads, should live
// on concrete implementations instead of being forced into this interface.
type Provider interface {
	Name() string
	CheckConnection(ctx context.Context) error
	SendPrompt(ctx context.Context, req PromptRequest) (PromptResponse, error)
}

// PromptRequest describes a single prompt completion request in provider-neutral
// terms. Concrete providers may support only a subset of these fields.
type PromptRequest struct {
	Model  string
	Prompt string
	System string

	// Options holds provider-specific generation options such as temperature,
	// top_p, num_ctx, seed, or stop sequences.
	Options map[string]any
}

// PromptResponse is the normalized response returned by Provider.SendPrompt.
type PromptResponse struct {
	Text string

	// Model is the model that produced the response when the provider reports it.
	Model string

	// Metadata contains provider-specific response details.
	Metadata map[string]any
}
