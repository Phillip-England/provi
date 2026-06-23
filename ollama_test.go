package provi

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestOllamaClientImplementsProvider(t *testing.T) {
	var _ Provider = (*OllamaClient)(nil)
}

func TestCheckConnection(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.URL.Path != "/api/version" {
			t.Fatalf("unexpected request %s %s", r.Method, r.URL.Path)
		}
		w.WriteHeader(http.StatusOK)
		json.NewEncoder(w).Encode(map[string]string{"version": "0.0.0-test"})
	}))
	defer server.Close()

	client, err := NewOllamaClient(WithOllamaBaseURL(server.URL))
	if err != nil {
		t.Fatal(err)
	}

	if err := client.CheckConnection(context.Background()); err != nil {
		t.Fatal(err)
	}
}

func TestSendPrompt(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/api/generate" {
			t.Fatalf("unexpected request %s %s", r.Method, r.URL.Path)
		}

		var body ollamaGenerateRequest
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatal(err)
		}
		if body.Model != "llama3.2" || body.Prompt != "hello" || body.Stream {
			t.Fatalf("unexpected body: %#v", body)
		}

		json.NewEncoder(w).Encode(map[string]any{
			"model":    "llama3.2",
			"response": "world",
			"done":     true,
		})
	}))
	defer server.Close()

	client, err := NewOllamaClient(WithOllamaBaseURL(server.URL))
	if err != nil {
		t.Fatal(err)
	}

	resp, err := client.SendPrompt(context.Background(), PromptRequest{
		Model:  "llama3.2",
		Prompt: "hello",
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text != "world" || resp.Model != "llama3.2" {
		t.Fatalf("unexpected response: %#v", resp)
	}
}

func TestListModels(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.URL.Path != "/api/tags" {
			t.Fatalf("unexpected request %s %s", r.Method, r.URL.Path)
		}
		json.NewEncoder(w).Encode(map[string]any{
			"models": []map[string]any{
				{"name": "llama3.2:latest", "model": "llama3.2:latest", "size": 123},
			},
		})
	}))
	defer server.Close()

	client, err := NewOllamaClient(WithOllamaBaseURL(server.URL))
	if err != nil {
		t.Fatal(err)
	}

	models, err := client.ListModels(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(models) != 1 || models[0].Name != "llama3.2:latest" {
		t.Fatalf("unexpected models: %#v", models)
	}
}

func TestPullModelWithProgress(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/api/pull" {
			t.Fatalf("unexpected request %s %s", r.Method, r.URL.Path)
		}

		w.Header().Set("Content-Type", "application/x-ndjson")
		w.Write([]byte(`{"status":"pulling manifest"}` + "\n"))
		w.Write([]byte(`{"status":"success"}` + "\n"))
	}))
	defer server.Close()

	client, err := NewOllamaClient(WithOllamaBaseURL(server.URL))
	if err != nil {
		t.Fatal(err)
	}

	var statuses []string
	err = client.PullModel(context.Background(), "llama3.2", func(progress OllamaPullProgress) {
		statuses = append(statuses, progress.Status)
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(statuses) != 2 || statuses[0] != "pulling manifest" || statuses[1] != "success" {
		t.Fatalf("unexpected statuses: %#v", statuses)
	}
}
