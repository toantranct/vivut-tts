/** What the pages know about the project. */
export default {
  name: 'ViVút',
  url: 'https://vivut.org',
  repository: 'https://github.com/toantranct/vivut-tts',
  model: 'https://huggingface.co/qtoan23/ViVut-1.0',
  pro: 'https://huggingface.co/qtoan23/ViVut-Pro-1.0',
  email: 'contact@vivut.org',
  security: 'security@vivut.org', // for weaknesses that others should not read about first
  /** Whether the pages show how to run the server with Docker: only after somebody has built the image and used it once. */
  docker: false,
  /**
   * The moods that the first page offers, such as ['vui', 'buon']. Only those that people recognized in a
   * blind listening test, and that all voices of the package have. None so far.
   */
  moods: [],
};
