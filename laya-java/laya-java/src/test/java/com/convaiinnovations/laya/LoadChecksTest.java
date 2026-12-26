package com.convaiinnovations.laya;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.convaiinnovations.laya.config.AgentConfig;
import com.convaiinnovations.laya.json.Json;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.logging.Handler;
import java.util.logging.LogRecord;
import java.util.logging.Logger;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;
import org.junit.jupiter.api.io.TempDir;

/** What loading a checkpoint refuses and warns about, replayed from {@code load_checks.json}. */
final class LoadChecksTest {

    @TempDir
    Path tempDir;

    @TestFactory
    @DisplayName("loading rl_agent_config.json refuses and warns as ONNXAgent does")
    @SuppressWarnings("unchecked")
    List<DynamicTest> matchesPython() {
        List<Object> cases = (List<Object>) Fixtures.load("load_checks.json").get("cases");
        assertTrue(cases.size() >= 19, "expected the load_checks cases, got " + cases.size());
        List<DynamicTest> tests = new ArrayList<>();
        for (Object raw : cases) {
            Map<String, Object> c = (Map<String, Object>) raw;
            String id = (String) c.get("id");
            tests.add(DynamicTest.dynamicTest(id, () -> replay(id, c)));
        }
        return tests;
    }

    @SuppressWarnings("unchecked")
    private void replay(String id, Map<String, Object> c) throws IOException {
        Path model = Files.createDirectories(tempDir.resolve(id));
        Files.writeString(model.resolve("rl_agent_config.json"), (String) c.get("config"),
                StandardCharsets.UTF_8);
        // The generator passes the config's table as the argument, the only way it applies.
        Map<String, Object> overrides = (Map<String, Object>)
                ((Map<String, Object>) Json.parse((String) c.get("config")))
                        .get("lang_temperatures");
        String error = (String) c.get("error");
        List<String> logged = new ArrayList<>();
        Handler handler = new Handler() {
            @Override
            public void publish(LogRecord record) {
                logged.add(record.getMessage());
            }

            @Override
            public void flush() {
            }

            @Override
            public void close() {
            }
        };
        Logger logger = Logger.getLogger(AgentConfig.class.getName());
        logger.addHandler(handler);
        try {
            if (error == null) {
                assertDoesNotThrow(() -> AgentConfig.fromModelDirectory(model, overrides));
            } else {
                IllegalArgumentException refused = assertThrows(IllegalArgumentException.class,
                        () -> AgentConfig.fromModelDirectory(model, overrides));
                // The language-override errors have this port's own wording.
                if (error.startsWith("option_layout")) {
                    assertEquals(error, refused.getMessage());
                }
            }
        } finally {
            logger.removeHandler(handler);
        }
        assertEquals(c.get("warnings"), logged);
    }

    @Test
    @DisplayName("Agent.open refuses the layout before it opens a graph")
    void openRefusesBeforeTheGraph() throws IOException {
        TinyCheckpoint.write(tempDir, 512, 192);
        Files.writeString(tempDir.resolve("rl_agent_config.json"),
                "{\"option_layout\": \"parallel\"}", StandardCharsets.UTF_8);
        IllegalArgumentException refused = assertThrows(IllegalArgumentException.class,
                () -> Agent.open(tempDir, tempDir.resolve("no-graph")));
        assertTrue(refused.getMessage().startsWith("option_layout='parallel'"),
                refused.getMessage());
    }

    @Test
    @DisplayName("parsing alone still accepts a layout the runtime cannot load")
    void parsingAcceptsAnyLayout() {
        assertEquals("parallel",
                AgentConfig.fromJson("{\"option_layout\": \"parallel\"}").optionLayout());
    }
}
