package provi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

const (
	defaultOllamaBaseURL = "http://localhost:11434"
)

// OllamaClient connects to an Ollama HTTP API server.
type OllamaClient struct {
	baseURL    *url.URL
	httpClient *http.Client
}

// OllamaOption configures an OllamaClient.
type OllamaOption func(*OllamaClient) error

// NewOllamaClient creates an Ollama client. By default it connects to
// http://localhost:11434, which is Ollama's default local endpoint.
func NewOllamaClient(opts ...OllamaOption) (*OllamaClient, error) {
	baseURL, err := url.Parse(defaultOllamaBaseURL)
	if err != nil {
		return nil, err
	}

	client := &OllamaClient{
		baseURL: baseURL,
		httpClient: &http.Client{
			Timeout: 5 * time.Minute,
		},
	}

	for _, opt := range opts {
		if err := opt(client); err != nil {
			return nil, err
		}
	}

	return client, nil
}

// WithOllamaBaseURL changes the Ollama API endpoint.
func WithOllamaBaseURL(rawURL string) OllamaOption {
	return func(c *OllamaClient) error {
		if strings.TrimSpace(rawURL) == "" {
			return errors.New("ollama base URL cannot be empty")
		}

		parsed, err := url.Parse(rawURL)
		if err != nil {
			return fmt.Errorf("parse ollama base URL: %w", err)
		}
		if parsed.Scheme == "" || parsed.Host == "" {
			return fmt.Errorf("ollama base URL must include scheme and host: %q", rawURL)
		}

		c.baseURL = parsed
		return nil
	}
}

// WithOllamaHTTPClient changes the HTTP client used by OllamaClient.
func WithOllamaHTTPClient(httpClient *http.Client) OllamaOption {
	return func(c *OllamaClient) error {
		if httpClient == nil {
			return errors.New("ollama HTTP client cannot be nil")
		}
		c.httpClient = httpClient
		return nil
	}
}

func (c *OllamaClient) Name() string {
	return "ollama"
}

// CheckConnection verifies the Ollama API is reachable.
func (c *OllamaClient) CheckConnection(ctx context.Context) error {
	req, err := c.newRequest(ctx, http.MethodGet, "/api/version", nil)
	if err != nil {
		return err
	}

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return fmt.Errorf("connect to ollama: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		return ollamaStatusError(resp)
	}

	return nil
}

// SendPrompt sends a non-streaming prompt generation request to Ollama.
func (c *OllamaClient) SendPrompt(ctx context.Context, req PromptRequest) (PromptResponse, error) {
	if strings.TrimSpace(req.Model) == "" {
		return PromptResponse{}, errors.New("model is required")
	}
	if strings.TrimSpace(req.Prompt) == "" {
		return PromptResponse{}, errors.New("prompt is required")
	}

	payload := ollamaGenerateRequest{
		Model:   req.Model,
		Prompt:  req.Prompt,
		System:  req.System,
		Options: req.Options,
		Stream:  false,
	}

	httpReq, err := c.newJSONRequest(ctx, "/api/generate", payload)
	if err != nil {
		return PromptResponse{}, err
	}

	var body ollamaGenerateResponse
	if err := c.doJSON(httpReq, &body); err != nil {
		return PromptResponse{}, err
	}

	return PromptResponse{
		Text:  body.Response,
		Model: body.Model,
		Metadata: map[string]any{
			"created_at":           body.CreatedAt,
			"done":                 body.Done,
			"context":              body.Context,
			"total_duration":       body.TotalDuration,
			"load_duration":        body.LoadDuration,
			"prompt_eval_count":    body.PromptEvalCount,
			"prompt_eval_duration": body.PromptEvalDuration,
			"eval_count":           body.EvalCount,
			"eval_duration":        body.EvalDuration,
		},
	}, nil
}

// OllamaModel describes a model available on the local Ollama server.
type OllamaModel struct {
	Name       string         `json:"name"`
	Model      string         `json:"model"`
	ModifiedAt time.Time      `json:"modified_at"`
	Size       int64          `json:"size"`
	Digest     string         `json:"digest"`
	Details    map[string]any `json:"details"`
}

// ListModels returns the models currently available to Ollama.
func (c *OllamaClient) ListModels(ctx context.Context) ([]OllamaModel, error) {
	req, err := c.newRequest(ctx, http.MethodGet, "/api/tags", nil)
	if err != nil {
		return nil, err
	}

	var body struct {
		Models []OllamaModel `json:"models"`
	}
	if err := c.doJSON(req, &body); err != nil {
		return nil, err
	}

	return body.Models, nil
}

// PullModel downloads a model into Ollama. The progress callback is optional.
func (c *OllamaClient) PullModel(ctx context.Context, model string, onProgress func(OllamaPullProgress)) error {
	if strings.TrimSpace(model) == "" {
		return errors.New("model is required")
	}

	payload := map[string]any{
		"name":   model,
		"stream": onProgress != nil,
	}

	req, err := c.newJSONRequest(ctx, "/api/pull", payload)
	if err != nil {
		return err
	}

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return fmt.Errorf("pull ollama model: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		return ollamaStatusError(resp)
	}

	if onProgress == nil {
		if _, err := io.Copy(io.Discard, resp.Body); err != nil {
			return fmt.Errorf("read ollama pull response: %w", err)
		}
		return nil
	}

	decoder := json.NewDecoder(resp.Body)
	for {
		var progress OllamaPullProgress
		if err := decoder.Decode(&progress); err != nil {
			if errors.Is(err, io.EOF) {
				return nil
			}
			return fmt.Errorf("decode ollama pull progress: %w", err)
		}
		onProgress(progress)
	}
}

// OllamaPullProgress is one streamed progress event from /api/pull.
type OllamaPullProgress struct {
	Status    string `json:"status"`
	Digest    string `json:"digest,omitempty"`
	Total     int64  `json:"total,omitempty"`
	Completed int64  `json:"completed,omitempty"`
}

type ollamaGenerateRequest struct {
	Model   string         `json:"model"`
	Prompt  string         `json:"prompt"`
	System  string         `json:"system,omitempty"`
	Options map[string]any `json:"options,omitempty"`
	Stream  bool           `json:"stream"`
}

type ollamaGenerateResponse struct {
	Model              string    `json:"model"`
	CreatedAt          time.Time `json:"created_at"`
	Response           string    `json:"response"`
	Done               bool      `json:"done"`
	Context            []int     `json:"context,omitempty"`
	TotalDuration      int64     `json:"total_duration,omitempty"`
	LoadDuration       int64     `json:"load_duration,omitempty"`
	PromptEvalCount    int       `json:"prompt_eval_count,omitempty"`
	PromptEvalDuration int64     `json:"prompt_eval_duration,omitempty"`
	EvalCount          int       `json:"eval_count,omitempty"`
	EvalDuration       int64     `json:"eval_duration,omitempty"`
}

func (c *OllamaClient) newJSONRequest(ctx context.Context, path string, payload any) (*http.Request, error) {
	var body bytes.Buffer
	if err := json.NewEncoder(&body).Encode(payload); err != nil {
		return nil, fmt.Errorf("encode ollama request: %w", err)
	}

	req, err := c.newRequest(ctx, http.MethodPost, path, &body)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	return req, nil
}

func (c *OllamaClient) newRequest(ctx context.Context, method string, path string, body io.Reader) (*http.Request, error) {
	endpoint := c.baseURL.ResolveReference(&url.URL{Path: path})
	req, err := http.NewRequestWithContext(ctx, method, endpoint.String(), body)
	if err != nil {
		return nil, fmt.Errorf("create ollama request: %w", err)
	}
	req.Header.Set("Accept", "application/json")
	return req, nil
}

func (c *OllamaClient) doJSON(req *http.Request, out any) error {
	resp, err := c.httpClient.Do(req)
	if err != nil {
		return fmt.Errorf("call ollama: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		return ollamaStatusError(resp)
	}

	if err := json.NewDecoder(resp.Body).Decode(out); err != nil {
		return fmt.Errorf("decode ollama response: %w", err)
	}

	return nil
}

func ollamaStatusError(resp *http.Response) error {
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
	message := strings.TrimSpace(string(body))
	if message == "" {
		message = resp.Status
	}
	return fmt.Errorf("ollama returned %s: %s", resp.Status, message)
}
