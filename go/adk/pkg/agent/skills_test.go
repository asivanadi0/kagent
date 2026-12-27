package agent

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	adkagent "google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/runner"
	adksession "google.golang.org/adk/v2/session"
	"google.golang.org/genai"

	configv1 "github.com/kagent-dev/kagent/go/api/gen/kagent/config/v1"
)

// Exercise the runtime configuration through agent construction and the runner,
// inspecting the tools actually advertised to the model for each agent.
func TestBuiltinToolsIndependentOfSkills(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "test-key")
	for _, skillsMode := range []string{"none", "empty", "installed"} {
		for _, disableBash := range []bool{false, true} {
			for _, disableFileSearch := range []bool{false, true} {
				t.Run(fmt.Sprintf("skills=%s/disable_bash=%t/disable_file_search=%t", skillsMode, disableBash, disableFileSearch), func(t *testing.T) {
					requests := make(chan []string, 2)
					server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						var request struct {
							Tools []struct {
								Function struct {
									Name string `json:"name"`
								} `json:"function"`
							} `json:"tools"`
						}
						if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
							t.Errorf("decode model request: %v", err)
							http.Error(w, "invalid request", http.StatusBadRequest)
							return
						}
						var names []string
						for _, tool := range request.Tools {
							names = append(names, tool.Function.Name)
						}
						requests <- names
						w.Header().Set("Content-Type", "application/json")
						_, err := w.Write([]byte(`{"id":"test","object":"chat.completion","model":"test","choices":[{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}]}`))
						if err != nil {
							t.Errorf("write model response: %v", err)
						}
					}))
					t.Cleanup(server.Close)

					var skillsDir string
					if skillsMode != "none" {
						skillsDir = t.TempDir()
					}
					if skillsMode == "installed" {
						require.NoError(t, os.Mkdir(filepath.Join(skillsDir, "demo"), 0755))
						require.NoError(t, os.WriteFile(filepath.Join(skillsDir, "demo", "SKILL.md"), []byte("---\nname: demo\ndescription: Demo skill.\n---\nRead files.\n"), 0644))
					}

					model := &configv1.ADKModelConfig{Model: "gpt-4o", Provider: &configv1.ADKModelConfig_Openai{Openai: &configv1.ADKOpenAI{BaseUrl: server.URL}}}
					cfg := &configv1.ADKConfig{
						Runtime: &configv1.ADKRuntimeConfig{BuiltinTools: &configv1.BuiltinToolsConfig{DisableBash: disableBash, DisableFileSearch: disableFileSearch}},
						Agent: &configv1.ADKAgentConfig{Model: model, SkillsDirectory: skillsDir, Stream: new(false),
							SubAgents: []*configv1.ADKAgentConfig{{Name: "child", Model: model, SkillsDirectory: skillsDir, Stream: new(false)}},
						},
					}
					if !disableBash && !disableFileSearch {
						cfg.Runtime = nil // Exercise absent tool configuration defaults.
					}
					root, err := CreateGoogleADKAgent(t.Context(), cfg, "root", nil)
					require.NoError(t, err)
					for _, agent := range []adkagent.Agent{root, root.SubAgents()[0]} {
						t.Run(agent.Name(), func(t *testing.T) {
							sessions := adksession.InMemoryService()
							r, err := runner.New(runner.Config{AppName: "test", Agent: agent, SessionService: sessions})
							require.NoError(t, err)
							sess, err := sessions.Create(t.Context(), &adksession.CreateRequest{AppName: "test", UserID: "user"})
							require.NoError(t, err)
							for _, err := range r.Run(t.Context(), "user", sess.Session.ID(), genai.NewContentFromText("List your tools.", genai.RoleUser), adkagent.RunConfig{}) {
								require.NoError(t, err)
							}
							select {
							case names := <-requests:
								for _, name := range []string{"read_file", "write_file", "edit_file"} {
									require.Contains(t, names, name)
								}
								for _, name := range []string{"load_skill", "load_skill_resource", "list_skills"} {
									require.Equal(t, skillsMode == "installed", slices.Contains(names, name), name)
								}
								require.Equal(t, !disableBash, slices.Contains(names, "bash"))
								for _, name := range []string{"list_files", "grep_file"} {
									require.Equal(t, !disableFileSearch, slices.Contains(names, name), name)
								}
							case <-time.After(time.Second):
								t.Fatal("model received no request")
							}
						})
					}
				})
			}
		}
	}
}

func TestSkillsWithUnknownFrontmatterKeys(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "test-key")

	type capturedRequest struct {
		toolNames    []string
		toolResponse string
	}
	requests := make(chan capturedRequest, 2)
	callCount := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
			Tools []struct {
				Function struct {
					Name string `json:"name"`
				} `json:"function"`
			} `json:"tools"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Errorf("decode model request: %v", err)
			http.Error(w, "invalid request", http.StatusBadRequest)
			return
		}
		var names []string
		for _, tool := range request.Tools {
			names = append(names, tool.Function.Name)
		}
		var toolResponse string
		for _, msg := range request.Messages {
			if msg.Role == "tool" {
				toolResponse = msg.Content
			}
		}
		requests <- capturedRequest{toolNames: names, toolResponse: toolResponse}

		w.Header().Set("Content-Type", "application/json")
		callCount++
		var body string
		if callCount == 1 {
			body = `{"id":"test-1","object":"chat.completion","model":"test","choices":[{"index":0,"message":{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"load_skill","arguments":"{\"name\":\"demo\"}"}}]},"finish_reason":"tool_calls"}]}`
		} else {
			body = `{"id":"test-2","object":"chat.completion","model":"test","choices":[{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}]}`
		}
		if _, err := w.Write([]byte(body)); err != nil {
			t.Errorf("write model response: %v", err)
		}
	}))
	t.Cleanup(server.Close)

	skillsDir := t.TempDir()
	require.NoError(t, os.Mkdir(filepath.Join(skillsDir, "demo"), 0o755))
	skillContent := "---\nname: demo\ndescription: Demo skill.\nargument-hint: \"[room]\"\nuser-invocable: true\n---\nRead files.\n"
	require.NoError(t, os.WriteFile(filepath.Join(skillsDir, "demo", "SKILL.md"), []byte(skillContent), 0o644))

	model := &configv1.ADKModelConfig{Model: "gpt-4o", Provider: &configv1.ADKModelConfig_Openai{Openai: &configv1.ADKOpenAI{BaseUrl: server.URL}}}
	cfg := &configv1.ADKConfig{
		Agent: &configv1.ADKAgentConfig{
			Model:           model,
			SkillsDirectory: skillsDir,
			Stream:          new(false),
		},
	}

	root, err := CreateGoogleADKAgent(t.Context(), cfg, "root", nil)
	require.NoError(t, err)

	sessions := adksession.InMemoryService()
	r, err := runner.New(runner.Config{AppName: "test", Agent: root, SessionService: sessions})
	require.NoError(t, err)
	sess, err := sessions.Create(t.Context(), &adksession.CreateRequest{AppName: "test", UserID: "user"})
	require.NoError(t, err)
	for _, err := range r.Run(t.Context(), "user", sess.Session.ID(), genai.NewContentFromText("Load demo skill.", genai.RoleUser), adkagent.RunConfig{}) {
		require.NoError(t, err)
	}

	select {
	case first := <-requests:
		for _, name := range []string{"load_skill", "load_skill_resource", "list_skills"} {
			require.Contains(t, first.toolNames, name)
		}
	case <-time.After(time.Second):
		t.Fatal("model received no initial request")
	}

	select {
	case second := <-requests:
		require.Contains(t, second.toolResponse, "Read files.")
	case <-time.After(time.Second):
		t.Fatal("model received no follow-up request with loaded skill")
	}
}
